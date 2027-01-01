// parallel.cpp  -  Phase 3: NewsDigest engine with MPI + OpenMP
// Build:  mpicxx -O2 -std=c++17 -fopenmp parallel.cpp -o newsdigest_parallel
// Run:    OMP_NUM_THREADS=2 mpirun -np 4 ./newsdigest_parallel articles.tsv output.json -k 10
//
// Where each lab is used:
//   Lab 1-2  : #pragma omp parallel, omp_get_thread_num / omp_get_max_threads
//   Lab 3-4  : #pragma omp for with schedule(dynamic/static) and reduction(+:...)
//   Lab 5    : #pragma omp sections (rank 0 writes two output files at the same time)
//   Lab 6    : #pragma omp single (one thread records the thread count)
//   Lab 7    : OMP_NUM_THREADS environment variable
//   Lab 8    : MPI_Init, MPI_Comm_rank, MPI_Comm_size, MPI_Wtime
//   Lab 10   : MPI_Allreduce with MPI_MAXLOC on (value, rank) pairs
//   Lab 11   : MPI_Barrier before timing each phase
//   Lab 12   : MPI_Bcast, MPI_Scatterv, MPI_Gatherv
//   Lab 13   : MPI_Allreduce (MPI_SUM) for document frequency and centroid sums

#include "common.hpp"
#include <climits>
#include <mpi.h>
#include <omp.h>

static void fail(int rank, const std::string& msg) {
    if (rank == 0) std::cerr << "error: " << msg << "\n";
    MPI_Finalize();
    std::exit(1);
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) fail(rank, std::string("usage: ") + argv[0] +
                         " input.tsv output.json [-k K] [-iters N] [-assign file]");
    std::string inPath = argv[1], outPath = argv[2], assignPath;
    int K = 10, maxIters = 30;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-k" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "-iters" && i + 1 < argc) maxIters = std::atoi(argv[++i]);
        else if (a == "-assign" && i + 1 < argc) assignPath = argv[++i];
    }
    if (K < 1) fail(rank, "K must be at least 1");

    // ================= 1. rank 0 reads the file =================
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    std::vector<Article> arts;            // full list, only on rank 0
    long long N = 0;
    int ok = 1;
    std::string err;
    if (rank == 0) {
        ok = load_tsv(inPath, arts, err) ? 1 : 0;
        N = arts.size();
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) fail(rank, err);
    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if (K > N) K = (int)N;
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    // ================= 2. split articles across processes (block distribution) =================
    // process r gets global articles [start[r], start[r+1])
    std::vector<long long> start(size + 1);
    for (int r = 0; r <= size; r++) start[r] = (long long)r * N / size;
    int nLocal = (int)(start[rank + 1] - start[rank]);
    long long first = start[rank];

    std::vector<int> docCounts(size), docDispl(size);
    for (int r = 0; r < size; r++) { docCounts[r] = (int)(start[r + 1] - start[r]); docDispl[r] = (int)start[r]; }

    // each article is sent as "title \x1F text"
    std::vector<int> allLen;
    std::string allChars;
    std::vector<int> charCounts(size, 0), charDispl(size, 0);
    if (rank == 0) {
        allLen.resize(N);
        for (long long i = 0; i < N; i++) {
            std::string s = arts[i].title + '\x1F' + arts[i].text;
            allLen[i] = (int)s.size();
            allChars += s;
        }
        long long off = 0;
        for (int r = 0; r < size; r++) {
            long long c = 0;
            for (long long i = start[r]; i < start[r + 1]; i++) c += allLen[i];
            charCounts[r] = (int)c; charDispl[r] = (int)off; off += c;
        }
    }
    std::vector<int> myLen(nLocal);
    MPI_Scatterv(allLen.data(), docCounts.data(), docDispl.data(), MPI_INT,
                 myLen.data(), nLocal, MPI_INT, 0, MPI_COMM_WORLD);
    int myChars = 0;
    for (int l : myLen) myChars += l;
    std::string buf(myChars, '\0');
    MPI_Scatterv(allChars.data(), charCounts.data(), charDispl.data(), MPI_CHAR,
                 &buf[0], myChars, MPI_CHAR, 0, MPI_COMM_WORLD);
    std::string().swap(allChars);

    std::vector<std::string> titles(nLocal), texts(nLocal);
    {
        size_t off = 0;
        for (int i = 0; i < nLocal; i++) {
            std::string s = buf.substr(off, myLen[i]);
            off += myLen[i];
            size_t sep = s.find('\x1F');
            titles[i] = s.substr(0, sep);
            texts[i] = (sep == std::string::npos) ? "" : s.substr(sep + 1);
        }
    }
    std::string().swap(buf);
    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    // ================= 3. TF-IDF (OpenMP inside each process) =================
    std::vector<SparseVec> vecs(nLocal);
    std::vector<long long> dfLocal(DIM, 0), df(DIM, 0);
    WordCounts wordCount;                                // word -> count in this process
    int nThreads = 1;

    #pragma omp parallel
    {
        #pragma omp single
        nThreads = omp_get_num_threads();

        std::vector<long long> myDf(DIM, 0);
        WordCounts myCount;

        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < nLocal; i++) {
            std::string full = titles[i] + ". " + texts[i];
            vecs[i] = term_counts(full);
            for (const auto& p : vecs[i]) myDf[p.first]++;
            for (const auto& w : tokenize(full)) myCount[w]++;
        }
        #pragma omp critical
        {
            for (int j = 0; j < DIM; j++) dfLocal[j] += myDf[j];
            for (const auto& kv : myCount) wordCount[kv.first] += kv.second;
        }
    }
    // global document frequency = sum over all processes
    MPI_Allreduce(dfLocal.data(), df.data(), DIM, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < nLocal; i++) to_tfidf(vecs[i], df, N);
    MPI_Barrier(MPI_COMM_WORLD);
    double t3 = MPI_Wtime();

    // ================= 4. K-means =================
    size_t KD = (size_t)K * DIM;
    std::vector<double> cent(KD, 0.0), sums(KD, 0.0);
    // start centroids: evenly spaced articles, whoever owns them adds them, then Allreduce
    for (int c = 0; c < K; c++) {
        long long d = (long long)c * N / K;
        if (d >= first && d < first + nLocal)
            for (const auto& p : vecs[d - first]) cent[(size_t)c * DIM + p.first] += p.second;
    }
    MPI_Allreduce(MPI_IN_PLACE, cent.data(), (int)KD, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    #pragma omp parallel for
    for (int c = 0; c < K; c++) normalize_row(&cent[(size_t)c * DIM]);

    std::vector<int> assign(nLocal, -1);
    std::vector<double> sim(nLocal, 0.0);
    std::vector<long long> counts(K);
    int iter = 0;
    for (iter = 1; iter <= maxIters; iter++) {
        long long changed = 0;
        #pragma omp parallel for schedule(static) reduction(+:changed)
        for (int i = 0; i < nLocal; i++) {
            int best = 0; double bs = -1.0;
            for (int c = 0; c < K; c++) {
                double s = dot(vecs[i], &cent[(size_t)c * DIM]);
                if (s > bs) { bs = s; best = c; }
            }
            if (assign[i] != best) changed++;
            assign[i] = best; sim[i] = bs;
        }
        // local sums: each thread owns whole clusters, so no two threads write the same row
        std::fill(sums.begin(), sums.end(), 0.0);
        #pragma omp parallel for schedule(dynamic)
        for (int c = 0; c < K; c++) {
            long long cnt = 0;
            double* row = &sums[(size_t)c * DIM];
            for (int i = 0; i < nLocal; i++) {
                if (assign[i] != c) continue;
                cnt++;
                for (const auto& p : vecs[i]) row[p.first] += p.second;
            }
            counts[c] = cnt;
        }
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), (int)KD, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, counts.data(), K, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

        #pragma omp parallel for
        for (int c = 0; c < K; c++) {
            if (counts[c] == 0) continue;          // empty cluster keeps its old centroid
            std::copy(sums.begin() + (size_t)c * DIM, sums.begin() + (size_t)(c + 1) * DIM,
                      cent.begin() + (size_t)c * DIM);
            normalize_row(&cent[(size_t)c * DIM]);
        }
        if (rank == 0) std::cerr << "iteration " << iter << ": " << changed << " articles changed cluster\n";
        if (changed == 0) break;
    }
    if (iter > maxIters) iter = maxIters;
    std::vector<double>().swap(sums);
    MPI_Barrier(MPI_COMM_WORLD);
    double t4 = MPI_Wtime();

    // ================= 5. topic words, summaries, results to rank 0 =================
    // 5a. rank 0 picks the top terms of every centroid and shares them
    int T = TOP_CENTROID_TERMS;
    std::vector<int> topIdx((size_t)K * T, -1);
    if (rank == 0)
        for (int c = 0; c < K; c++) {
            auto t = top_indices(&cent[(size_t)c * DIM], T);
            for (size_t j = 0; j < t.size(); j++) topIdx[(size_t)c * T + j] = t[j];
        }
    MPI_Bcast(topIdx.data(), K * T, MPI_INT, 0, MPI_COMM_WORLD);

    // 5b. name each top index by its most frequent word. Every process finds its local
    //     best word; MAXLOC on (count, rank) says which process has the strongest one.
    std::vector<std::string> localWord;
    std::vector<long long> localCnt;
    best_words(wordCount, topIdx, localWord, localCnt);
    struct LongInt { long val; int rank; };          // layout of MPI_LONG_INT
    std::vector<LongInt> mine(K * T), winner(K * T);
    for (int j = 0; j < K * T; j++) { mine[j].val = (long)localCnt[j]; mine[j].rank = rank; }
    MPI_Allreduce(mine.data(), winner.data(), K * T, MPI_LONG_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    std::string myWords;
    for (int j = 0; j < K * T; j++) {
        if (winner[j].rank == rank) myWords += localWord[j];
        myWords += '\n';
    }

    // 5c. local summary candidates, one OpenMP thread per cluster
    std::vector<std::vector<int>> members(K);
    for (int i = 0; i < nLocal; i++) members[assign[i]].push_back(i);
    std::vector<std::vector<Sentence>> cands(K);
    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < K; c++) {
        const double* row = &cent[(size_t)c * DIM];
        for (int i : members[c]) {
            auto sents = split_sentences(texts[i]);
            for (int s = 0; s < (int)sents.size(); s++) {
                double sc = sentence_score(sents[s], row);
                if (sc > 0) cands[c].push_back({sc, first + i, s, sents[s]});
            }
            if (cands[c].size() > 200) keep_best(cands[c], SUMMARY_CANDIDATES);
        }
        keep_best(cands[c], SUMMARY_CANDIDATES);
    }
    std::string myCands;
    for (int c = 0; c < K; c++)
        for (const auto& s : cands[c]) {
            char head[96];
            std::snprintf(head, sizeof head, "%d\t%.17g\t%lld\t%d\t", c, s.score, s.doc, s.pos);
            myCands += head + s.text + "\n";
        }

    // 5d. gather everything on rank 0
    auto gatherString = [&](const std::string& s) {
        int len = (int)s.size();
        std::vector<int> lens(size), displ(size, 0);
        MPI_Gather(&len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::string all;
        if (rank == 0) {
            int tot = 0;
            for (int r = 0; r < size; r++) { displ[r] = tot; tot += lens[r]; }
            all.resize(tot);
        }
        MPI_Gatherv(s.data(), len, MPI_CHAR, rank == 0 ? &all[0] : nullptr,
                    lens.data(), displ.data(), MPI_CHAR, 0, MPI_COMM_WORLD);
        std::vector<std::string> parts;
        if (rank == 0)
            for (int r = 0; r < size; r++) parts.push_back(all.substr(displ[r], lens[r]));
        return parts;
    };
    std::vector<std::string> wordParts = gatherString(myWords);
    std::vector<std::string> candParts = gatherString(myCands);

    std::vector<int> allAssign(rank == 0 ? N : 0);
    std::vector<double> allSim(rank == 0 ? N : 0);
    MPI_Gatherv(assign.data(), nLocal, MPI_INT, allAssign.data(), docCounts.data(), docDispl.data(),
                MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(sim.data(), nLocal, MPI_DOUBLE, allSim.data(), docCounts.data(), docDispl.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::vector<TopicResult> topics(K);
        // words for the top terms, taken from the winning process
        std::vector<std::vector<std::string>> wordsByRank(size);
        for (int r = 0; r < size; r++) {
            std::istringstream ss(wordParts[r]);
            std::string w;
            while (std::getline(ss, w)) wordsByRank[r].push_back(w);
        }
        for (int c = 0; c < K; c++)
            for (int j = 0; j < T; j++) {
                int idx = c * T + j, h = topIdx[idx];
                if (h < 0) break;
                const std::string& w = wordsByRank[winner[idx].rank][idx];
                topics[c].terms.push_back({w, cent[(size_t)c * DIM + h]});
                if (j < TOP_LABEL_WORDS) topics[c].label.push_back(w);
            }
        // summaries from all candidates
        std::vector<std::vector<Sentence>> allCands(K);
        for (int r = 0; r < size; r++) {
            std::istringstream ss(candParts[r]);
            std::string line;
            while (std::getline(ss, line)) {
                std::istringstream ls(line);
                std::string c, sc, d, p, txt;
                std::getline(ls, c, '\t'); std::getline(ls, sc, '\t');
                std::getline(ls, d, '\t'); std::getline(ls, p, '\t'); std::getline(ls, txt);
                allCands[std::stoi(c)].push_back({std::stod(sc), std::stoll(d), std::stoi(p), txt});
            }
        }
        for (int c = 0; c < K; c++) {
            keep_best(allCands[c], SUMMARY_CANDIDATES);   // same candidate count as the serial version
            topics[c].summary = pick_summary(allCands[c]);
        }
        for (long long i = 0; i < N; i++) topics[allAssign[i]].members.push_back({i, allSim[i]});
        for (int c = 0; c < K; c++)
            std::sort(topics[c].members.begin(), topics[c].members.end(),
                [](const std::pair<long long,double>& a, const std::pair<long long,double>& b) {
                    if (a.second != b.second) return a.second > b.second;
                    return a.first < b.first;
                });
        double t5 = MPI_Wtime();

        std::vector<std::pair<std::string, double>> timing = {
            {"read", t1 - t0}, {"distribute", t2 - t1}, {"tfidf", t3 - t2},
            {"kmeans", t4 - t3}, {"summary", t5 - t4}, {"total", t5 - t0}};
        bool wroteJson = true;
        // two output files written at the same time by two threads
        #pragma omp parallel sections
        {
            #pragma omp section
            { wroteJson = write_json(outPath, arts, topics, K, iter, size, nThreads, timing); }
            #pragma omp section
            {
                if (!assignPath.empty()) {
                    std::ofstream af(assignPath);
                    for (long long i = 0; i < N; i++) af << i << " " << allAssign[i] << "\n";
                }
            }
        }
        if (!wroteJson) std::cerr << "error: cannot write " << outPath << "\n";
        std::printf("articles=%lld k=%d iterations=%d processes=%d threads=%d total_time=%.3f s\n",
                    N, K, iter, size, nThreads, t5 - t0);
    }
    MPI_Finalize();
    return 0;
}
