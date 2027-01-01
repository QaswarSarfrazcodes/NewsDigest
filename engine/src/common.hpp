// common.hpp
// Shared code for the serial and the parallel NewsDigest engine.
// Both versions use exactly these functions, so their results can be compared.

#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ---------------- settings ----------------
const int DIM = 1 << 16;          // feature hashing: every word maps to 0..65535
const int MIN_WORD_LEN = 3;       // ignore very short words
const int TOP_LABEL_WORDS = 5;    // words used as the topic name
const int TOP_CENTROID_TERMS = 30;// terms saved per topic (used for day-to-day tracking)
const int SUMMARY_SENTENCES = 3;  // sentences in each summary
const int SUMMARY_CANDIDATES = 10;// best sentences kept per cluster before the final pick

// ---------------- data types ----------------
struct Article {
    std::string id, date, label, title, text;
};

// sparse vector: (index, value) pairs sorted by index
typedef std::vector<std::pair<int, float>> SparseVec;

struct Sentence {
    double score;
    long long doc;      // global article index (used to break ties the same way everywhere)
    int pos;            // sentence number inside the article
    std::string text;
};

// ---------------- stopwords ----------------
inline const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> sw = {
        "a","about","above","after","again","against","all","also","am","an","and","any","are",
        "around","as","at","be","because","been","before","being","below","between","both","but",
        "by","can","could","did","do","does","doing","down","during","each","few","for","from",
        "further","had","has","have","having","he","her","here","hers","herself","him","himself",
        "his","how","however","i","if","in","into","is","it","its","itself","just","last","like",
        "made","make","many","may","me","might","more","most","much","must","my","myself","new",
        "news","no","nor","not","now","of","off","on","once","one","only","or","other","our",
        "ours","ourselves","out","over","own","said","same","say","says","she","should","since",
        "so","some","still","such","than","that","the","their","theirs","them","themselves",
        "then","there","these","they","this","those","three","through","to","too","two","under",
        "until","up","us","very","was","way","we","were","what","when","where","which","while",
        "who","whom","why","will","with","would","year","years","yet","you","your","yours",
        "yourself","yourselves","told","get","got","going","back","well","even","first","people",
        "time","week","day","next","another","around","per","cent","mr","mrs","ms","reuters","ap",
        "quot","amp","lt","gt","http","www","com",
        "didn","doesn","don","isn","wasn","weren","aren","couldn","wouldn","shouldn","haven","hasn",
        "hadn","won","can","ll","ve","re"};
    return sw;
}

// Load extra stopwords from a file (one word per line). Optional.
inline void load_extra_stopwords(const std::string& path, std::unordered_set<std::string>& extra) {
    std::ifstream f(path);
    std::string w;
    while (f >> w) extra.insert(w);
}

// ---------------- text helpers ----------------

// Split text into lowercase words. Keeps letters only, drops stopwords and short words.
inline std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> words;
    std::string cur;
    const auto& sw = stopwords();
    for (size_t i = 0; i <= text.size(); i++) {
        unsigned char c = (i < text.size()) ? (unsigned char)text[i] : ' ';
        if (std::isalpha(c)) {
            cur += (char)std::tolower(c);
        } else if (!cur.empty()) {
            if ((int)cur.size() >= MIN_WORD_LEN && !sw.count(cur)) words.push_back(cur);
            cur.clear();
        }
    }
    return words;
}

// FNV-1a hash -> index in 0..DIM-1 (feature hashing, so no shared vocabulary is needed)
inline int hash_word(const std::string& w) {
    uint32_t h = 2166136261u;
    for (unsigned char c : w) { h ^= c; h *= 16777619u; }
    return (int)(h % DIM);
}

// Term counts of one article as a sparse vector (values = raw counts)
inline SparseVec term_counts(const std::string& text) {
    std::unordered_map<int, int> cnt;
    for (const auto& w : tokenize(text)) cnt[hash_word(w)]++;
    SparseVec v;
    v.reserve(cnt.size());
    for (const auto& kv : cnt) v.push_back({kv.first, (float)kv.second});
    std::sort(v.begin(), v.end());
    return v;
}

// IDF of one term: smooth version, never zero or negative
inline double idf_value(long long N, long long df) {
    return std::log((double)(N + 1) / (double)(df + 1)) + 1.0;
}

// Turn raw counts into a normalized TF-IDF vector (in place)
inline void to_tfidf(SparseVec& v, const std::vector<long long>& df, long long N) {
    double norm = 0.0;
    for (auto& p : v) {
        double tf = 1.0 + std::log((double)p.second);        // sublinear tf
        double w = tf * idf_value(N, df[p.first]);
        p.second = (float)w;
        norm += w * w;
    }
    norm = std::sqrt(norm);
    if (norm > 0) for (auto& p : v) p.second = (float)(p.second / norm);
}

// Dot product of a sparse article vector and one dense centroid row
inline double dot(const SparseVec& v, const double* centroid) {
    double s = 0.0;
    for (const auto& p : v) s += p.second * centroid[p.first];
    return s;
}

// Normalize one dense centroid row to length 1
inline void normalize_row(double* row) {
    double n = 0.0;
    for (int j = 0; j < DIM; j++) n += row[j] * row[j];
    n = std::sqrt(n);
    if (n > 0) for (int j = 0; j < DIM; j++) row[j] /= n;
}

// Indices of the largest values in a centroid row
inline std::vector<int> top_indices(const double* row, int count) {
    std::vector<int> idx;
    std::vector<std::pair<double, int>> all;
    for (int j = 0; j < DIM; j++) if (row[j] > 0) all.push_back({row[j], j});
    int m = std::min(count, (int)all.size());
    std::partial_sort(all.begin(), all.begin() + m, all.end(),
        [](const std::pair<double,int>& a, const std::pair<double,int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
    for (int i = 0; i < m; i++) idx.push_back(all[i].second);
    return idx;
}

// Is the '.' at text[i] the end of a sentence?
// Not after a known abbreviation (Mr. No. Inc.), an initial (J.), a dotted word (U.S.),
// or when a lowercase word or a digit follows.
inline bool sentence_end(const std::string& text, size_t i) {
    char c = text[i];
    if (c != '.' && c != '!' && c != '?') return false;
    if (i + 1 < text.size() && text[i + 1] != ' ' && text[i + 1] != '"' && text[i + 1] != '\'') return false;
    if (c != '.') return true;
    size_t b = text.rfind(' ', i);
    std::string word = text.substr(b == std::string::npos ? 0 : b + 1, i - (b == std::string::npos ? 0 : b + 1));
    static const std::unordered_set<std::string> abbrev = {
        "Mr","Mrs","Ms","Dr","St","No","Nos","Inc","Corp","Co","Ltd","Jr","Sr","Gen","Gov","Sen",
        "Rep","Lt","Col","Sgt","Prof","Rev","Mt","Ft","vs","etc","Jan","Feb","Mar","Apr","Aug",
        "Sept","Sep","Oct","Nov","Dec"};
    if (abbrev.count(word)) return false;
    if (word.size() == 1 && std::isupper((unsigned char)word[0])) return false;   // initials: J. Smith
    if (word.find('.') != std::string::npos && std::isalpha((unsigned char)word[0])) return false; // U.S, e.g
    size_t n = i + 1;
    while (n < text.size() && (text[n] == ' ' || text[n] == '"' || text[n] == '\'')) n++;
    if (n < text.size() && (std::islower((unsigned char)text[n]) || std::isdigit((unsigned char)text[n]))) return false;
    return true;
}

// Split an article into sentences. Pieces longer than 60 words (text without
// punctuation) are cut into 30-word chunks.
inline std::vector<std::string> split_sentences(const std::string& text) {
    std::vector<std::string> raw, out;
    std::string cur;
    for (size_t i = 0; i < text.size(); i++) {
        cur += text[i];
        if (sentence_end(text, i)) {
            if (i + 1 < text.size() && (text[i + 1] == '"' || text[i + 1] == '\'')) { cur += text[++i]; }
            raw.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) raw.push_back(cur);
    for (auto& s : raw) {
        std::istringstream ss(s);
        std::vector<std::string> w;
        std::string t;
        while (ss >> t) w.push_back(t);
        if (w.size() <= 60) {                       // a normal sentence: keep it whole
            if (!w.empty()) out.push_back(s.substr(s.find_first_not_of(' ')));
            continue;
        }
        for (size_t i = 0; i < w.size(); i += 30) {   // text without punctuation: 30-word pieces
            std::string piece;
            for (size_t j = i; j < std::min(w.size(), i + 30); j++) piece += (j > i ? " " : "") + w[j];
            if (!piece.empty()) out.push_back(piece);
        }
    }
    return out;
}

// Most frequent word for every needed hash index (several words can share one index).
// counts: word -> number of times seen. Ties go to the alphabetically smaller word.
typedef std::unordered_map<std::string, long long> WordCounts;
inline void best_words(const WordCounts& counts, const std::vector<int>& needed,
                       std::vector<std::string>& word, std::vector<long long>& cnt) {
    std::unordered_map<int, std::vector<int>> where;      // hash index -> positions in needed
    for (int j = 0; j < (int)needed.size(); j++) if (needed[j] >= 0) where[needed[j]].push_back(j);
    word.assign(needed.size(), "");
    cnt.assign(needed.size(), 0);
    for (const auto& kv : counts) {
        auto it = where.find(hash_word(kv.first));
        if (it == where.end()) continue;
        for (int j : it->second)
            if (kv.second > cnt[j] || (kv.second == cnt[j] && kv.first < word[j])) {
                word[j] = kv.first; cnt[j] = kv.second;
            }
    }
}

// Score a sentence against its topic centroid: average centroid weight of its words.
// Sentences that are too short, too long or start in the middle (lowercase) get score 0.
inline double sentence_score(const std::string& s, const double* centroid) {
    if (s.empty()) return 0.0;
    unsigned char f = (unsigned char)s[0];
    if (!(std::isupper(f) || std::isdigit(f) || f == '"' || f == '\'')) return 0.0;
    std::vector<std::string> words = tokenize(s);
    int total_words = 0;
    { std::istringstream ss(s); std::string t; while (ss >> t) total_words++; }
    if (total_words < 8 || total_words > 45 || words.empty()) return 0.0;
    std::unordered_set<int> seen;
    double sum = 0.0;
    for (const auto& w : words) {
        int h = hash_word(w);
        if (seen.insert(h).second) sum += centroid[h];
    }
    return sum / std::sqrt((double)words.size());
}

// Order for picking sentences: higher score first, then lower article index, then position
inline bool better_sentence(const Sentence& a, const Sentence& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.doc != b.doc) return a.doc < b.doc;
    return a.pos < b.pos;
}

// Word overlap between two sentences (Jaccard). Used to skip near-duplicates.
inline double overlap(const std::string& a, const std::string& b) {
    auto wa = tokenize(a), wb = tokenize(b);
    std::unordered_set<std::string> A(wa.begin(), wa.end()), B(wb.begin(), wb.end());
    if (A.empty() || B.empty()) return 0.0;
    int inter = 0;
    for (const auto& w : A) inter += B.count(w);
    return (double)inter / (double)(A.size() + B.size() - inter);
}

// Keep the best SUMMARY_CANDIDATES sentences of a list
inline void keep_best(std::vector<Sentence>& v, size_t n) {
    std::sort(v.begin(), v.end(), better_sentence);
    if (v.size() > n) v.resize(n);
}

// Final summary: best sentences without near-duplicates
inline std::vector<std::string> pick_summary(std::vector<Sentence> cands) {
    std::sort(cands.begin(), cands.end(), better_sentence);
    std::vector<std::string> out;
    for (const auto& c : cands) {
        if (c.score <= 0) break;
        bool dup = false;
        for (const auto& o : out) if (overlap(o, c.text) > 0.5) { dup = true; break; }
        if (!dup) out.push_back(c.text);
        if ((int)out.size() == SUMMARY_SENTENCES) break;
    }
    return out;
}

// ---------------- file input ----------------
// articles.tsv: id <TAB> date <TAB> label <TAB> title <TAB> text   (first line is a header)
inline bool load_tsv(const std::string& path, std::vector<Article>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open input file: " + path; return false; }
    std::string line;
    if (!std::getline(f, line)) { err = "input file is empty"; return false; }
    long long lineno = 1;
    while (std::getline(f, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cols;
        std::string c;
        std::istringstream ss(line);
        while (std::getline(ss, c, '\t')) cols.push_back(c);
        if (cols.size() < 5) {
            std::cerr << "warning: skipping line " << lineno << " (expected 5 columns)\n";
            continue;
        }
        out.push_back({cols[0], cols[1], cols[2], cols[3], cols[4]});
    }
    if (out.empty()) { err = "no valid articles in input file"; return false; }
    return true;
}

// ---------------- JSON output helpers ----------------
inline std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

struct TopicResult {
    std::vector<std::string> label;
    std::vector<std::pair<std::string, double>> terms;   // word, weight
    std::vector<std::string> summary;
    std::vector<std::pair<long long, double>> members;  // article index, similarity
};

// Write the final result file read by the web app
inline bool write_json(const std::string& path, const std::vector<Article>& arts,
                       const std::vector<TopicResult>& topics, int k, int iterations,
                       int procs, int threads,
                       const std::vector<std::pair<std::string, double>>& timing) {
    std::ofstream f(path);
    if (!f) return false;
    f << "{\n  \"num_articles\": " << arts.size() << ",\n  \"k\": " << k
      << ",\n  \"iterations\": " << iterations << ",\n  \"processes\": " << procs
      << ",\n  \"threads\": " << threads << ",\n  \"timing\": {";
    for (size_t i = 0; i < timing.size(); i++)
        f << (i ? ", " : "") << "\"" << timing[i].first << "\": " << timing[i].second;
    f << "},\n  \"topics\": [\n";
    bool firstTopic = true;
    for (size_t t = 0; t < topics.size(); t++) {
        const auto& T = topics[t];
        if (T.members.empty()) continue;
        f << (firstTopic ? "" : ",\n") << "    {\"id\": " << t << ", \"size\": " << T.members.size()
          << ",\n     \"label\": [";
        firstTopic = false;
        for (size_t i = 0; i < T.label.size(); i++)
            f << (i ? ", " : "") << "\"" << json_escape(T.label[i]) << "\"";
        f << "],\n     \"terms\": {";
        for (size_t i = 0; i < T.terms.size(); i++)
            f << (i ? ", " : "") << "\"" << json_escape(T.terms[i].first) << "\": " << T.terms[i].second;
        f << "},\n     \"summary\": [";
        for (size_t i = 0; i < T.summary.size(); i++)
            f << (i ? ", " : "") << "\"" << json_escape(T.summary[i]) << "\"";
        f << "],\n     \"articles\": [";
        for (size_t i = 0; i < T.members.size(); i++) {
            const Article& a = arts[T.members[i].first];
            f << (i ? ",\n       " : "\n       ") << "{\"id\": \"" << json_escape(a.id)
              << "\", \"score\": " << T.members[i].second << "}";
        }
        f << "]}";
    }
    f << "\n  ]\n}\n";
    return true;
}
