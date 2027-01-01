// serial.cpp  -  Phase 2: single-threaded NewsDigest engine (no MPI, no OpenMP)
// Build:  g++ -O2 -std=c++17 serial.cpp -o newsdigest_serial
// Run:    ./newsdigest_serial articles.tsv output.json -k 10

#include "common.hpp"
#include <chrono>

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " input.tsv output.json [-k K] [-iters N] [-assign file]\n";
        return 1;
    }
    std::string inPath = argv[1], outPath = argv[2], assignPath;
    int K = 10, maxIters = 30;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-k" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "-iters" && i + 1 < argc) maxIters = std::atoi(argv[++i]);
        else if (a == "-assign" && i + 1 < argc) assignPath = argv[++i];
    }
    if (K < 1) { std::cerr << "error: K must be at least 1\n"; return 1; }

    double t0 = now();
    std::vector<Article> arts;
    std::string err;
    if (!load_tsv(inPath, arts, err)) { std::cerr << "error: " << err << "\n"; return 1; }
    long long N = arts.size();
    if (K > N) K = (int)N;
    double t1 = now();

    // ---- 1. term counts + document frequency + first word seen for every index ----
    std::vector<SparseVec> vecs(N);
    std::vector<long long> df(DIM, 0);
    WordCounts wordCount;                                // used later to name the topics
    for (long long i = 0; i < N; i++) {
        vecs[i] = term_counts(arts[i].title + ". " + arts[i].text);
        for (const auto& p : vecs[i]) df[p.first]++;
        for (const auto& w : tokenize(arts[i].title + ". " + arts[i].text)) wordCount[w]++;
    }
    // ---- 2. TF-IDF ----
    for (long long i = 0; i < N; i++) to_tfidf(vecs[i], df, N);
    double t2 = now();

    // ---- 3. K-means (cosine similarity) ----
    std::vector<double> cent((size_t)K * DIM, 0.0);
    for (int c = 0; c < K; c++) {                       // start: evenly spaced articles
        long long d = (long long)c * N / K;
        for (const auto& p : vecs[d]) cent[(size_t)c * DIM + p.first] += p.second;
        normalize_row(&cent[(size_t)c * DIM]);
    }
    std::vector<int> assign(N, -1);
    std::vector<double> sim(N, 0.0);
    int iter = 0;
    for (iter = 1; iter <= maxIters; iter++) {
        long long changed = 0;
        for (long long i = 0; i < N; i++) {
            int best = 0; double bs = -1.0;
            for (int c = 0; c < K; c++) {
                double s = dot(vecs[i], &cent[(size_t)c * DIM]);
                if (s > bs) { bs = s; best = c; }
            }
            if (assign[i] != best) changed++;
            assign[i] = best; sim[i] = bs;
        }
        // new centroids = normalized sum of member vectors
        std::vector<double> sums((size_t)K * DIM, 0.0);
        std::vector<long long> counts(K, 0);
        for (long long i = 0; i < N; i++) {
            int c = assign[i]; counts[c]++;
            for (const auto& p : vecs[i]) sums[(size_t)c * DIM + p.first] += p.second;
        }
        for (int c = 0; c < K; c++) {
            if (counts[c] == 0) continue;               // empty cluster keeps old centroid
            std::copy(sums.begin() + (size_t)c * DIM, sums.begin() + (size_t)(c + 1) * DIM,
                      cent.begin() + (size_t)c * DIM);
            normalize_row(&cent[(size_t)c * DIM]);
        }
        std::cerr << "iteration " << iter << ": " << changed << " articles changed cluster\n";
        if (changed == 0) break;
    }
    if (iter > maxIters) iter = maxIters;
    double t3 = now();

    // ---- 4. topic names, terms, summaries ----
    std::vector<TopicResult> topics(K);
    std::vector<std::vector<Sentence>> cands(K);
    for (long long i = 0; i < N; i++) {
        int c = assign[i];
        topics[c].members.push_back({i, sim[i]});
        auto sents = split_sentences(arts[i].text);
        for (int s = 0; s < (int)sents.size(); s++) {
            double sc = sentence_score(sents[s], &cent[(size_t)c * DIM]);
            if (sc > 0) cands[c].push_back({sc, i, s, sents[s]});
        }
        if (cands[c].size() > 200) keep_best(cands[c], SUMMARY_CANDIDATES);
    }
    for (int c = 0; c < K; c++) {
        const double* row = &cent[(size_t)c * DIM];
        auto top = top_indices(row, TOP_CENTROID_TERMS);
        std::vector<std::string> words; std::vector<long long> wc;
        best_words(wordCount, top, words, wc);
        for (size_t j = 0; j < top.size(); j++) {
            topics[c].terms.push_back({words[j], row[top[j]]});
            if ((int)j < TOP_LABEL_WORDS) topics[c].label.push_back(words[j]);
        }
        keep_best(cands[c], SUMMARY_CANDIDATES);
        topics[c].summary = pick_summary(cands[c]);
        std::sort(topics[c].members.begin(), topics[c].members.end(),
            [](const std::pair<long long,double>& a, const std::pair<long long,double>& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
    }
    double t4 = now();

    std::vector<std::pair<std::string, double>> timing = {
        {"read", t1 - t0}, {"tfidf", t2 - t1}, {"kmeans", t3 - t2},
        {"summary", t4 - t3}, {"total", t4 - t0}};
    if (!write_json(outPath, arts, topics, K, iter, 1, 1, timing)) {
        std::cerr << "error: cannot write " << outPath << "\n"; return 1;
    }
    if (!assignPath.empty()) {
        std::ofstream af(assignPath);
        for (long long i = 0; i < N; i++) af << i << " " << assign[i] << "\n";
    }
    std::printf("articles=%lld k=%d iterations=%d total_time=%.3f s\n", N, K, iter, t4 - t0);
    return 0;
}
