// Unit tests for the shared engine functions (common.hpp).
// Build and run:  g++ -std=c++17 -I../engine/src test_common.cpp -o test_common && ./test_common
#include "common.hpp"
#include <cassert>

static int passed = 0;
#define CHECK(cond) do { if (!(cond)) { std::cerr << "FAILED line " << __LINE__ << ": " #cond "\n"; return 1; } passed++; } while (0)

int main() {
    // tokenize: lowercase, letters only, stopwords and short words removed
    auto w = tokenize("The Prime Minister met 3 MPs in London, said Reuters.");
    CHECK((w == std::vector<std::string>{"prime", "minister", "met", "mps", "london"}));
    CHECK(tokenize("").empty());
    CHECK(tokenize("a an the of 123 !!").empty());

    // hashing always inside 0..DIM-1 and the same word gives the same index
    CHECK(hash_word("cricket") == hash_word("cricket"));
    for (const char* s : {"a", "zzzz", "pakistan", "economy"}) CHECK(hash_word(s) >= 0 && hash_word(s) < DIM);

    // TF-IDF vectors have length 1
    std::vector<long long> df(DIM, 0);
    SparseVec v = term_counts("cricket cricket match pakistan");
    for (auto& p : v) df[p.first] = 1;
    to_tfidf(v, df, 10);
    double n = 0; for (auto& p : v) n += p.second * p.second;
    CHECK(std::fabs(n - 1.0) < 1e-6);
    CHECK(v.size() == 3);

    // sentence splitting keeps abbreviations together
    auto s = split_sentences("Mr. Smith went to the U.S. on Monday. He met No. 10 staff! Then he left.");
    CHECK(s.size() == 3);
    CHECK(s[0] == "Mr. Smith went to the U.S. on Monday.");
    CHECK(split_sentences("").empty());
    CHECK(split_sentences("Sales rose 6.5%. Consumer spending grew in June. Johnson won.").size() == 3);

    // summary: no near-duplicates, at most SUMMARY_SENTENCES
    std::vector<Sentence> c = {
        {0.9, 1, 0, "Pakistan won the cricket match against England in Lahore today."},
        {0.8, 2, 0, "Pakistan won the cricket match against England in Lahore today!"},
        {0.7, 3, 0, "The captain praised the bowlers after the long and difficult series."},
        {0.6, 4, 0, "Fans celebrated in the streets of Karachi late into the night."},
        {0.5, 5, 0, "Tickets for the next series will go on sale next month online."}};
    auto sum = pick_summary(c);
    CHECK((int)sum.size() == SUMMARY_SENTENCES);
    CHECK(sum[1] == c[2].text);           // the duplicate (score 0.8) was skipped

    // JSON escaping
    CHECK(json_escape("a\"b\\c\n") == "a\\\"b\\\\c\\n");

    std::cout << "all " << passed << " checks passed\n";
    return 0;
}
