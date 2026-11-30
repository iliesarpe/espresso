// dataset_stats.cpp
//
// Computes exact structural statistics for a weighted edge-list graph
// (`u v [w]` per line, `#`/`%` comments ignored -- same format
// common.load_graph_csr reads): node/edge counts, degeneracy, max degree,
// exact triangle count, |Wset| = number of induced wedges (2-paths (u,v,w)
// with {u,w} not in E, per the manuscript -- i.e. sum_v C(deg(v),2) minus
// the 3 wedges each triangle closes), |W_max| = max_e (deg(u)+deg(v)-2-2*
// triangles(e)) (the same quantity n-espresso.py derives gamma from), and
// the average edge clustering coefficient c.
//
// Unlike the Python Chiba-Nishizeki path (common.chiba_nishizeki_csr), this
// never materializes the list of triangles -- only running per-edge counts
// are kept -- so it stays cheap on dense graphs (e.g. bio-mouse-gene) where
// the triangle-triple array itself would exhaust memory.
//
// Usage: ./dataset_stats <edgelist_path> <dataset_name>
// Prints one line of JSON to stdout.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <edgelist_path> <dataset_name>\n";
        return 1;
    }
    const std::string path = argv[1];
    const std::string dataset = argv[2];
    auto t0 = Clock::now();

    // --- Read edge list, remap raw ids to [0, n), dedup, drop self-loops ---
    std::ifstream in(path);
    if (!in) {
        std::cerr << "could not open " << path << "\n";
        return 1;
    }
    std::unordered_map<long long, int> id_map;
    id_map.reserve(1 << 20);
    std::vector<int> raw_a, raw_b;
    raw_a.reserve(1 << 20);
    raw_b.reserve(1 << 20);

    auto get_id = [&](long long raw) -> int {
        auto it = id_map.find(raw);
        if (it != id_map.end()) return it->second;
        int idx = static_cast<int>(id_map.size());
        id_map.emplace(raw, idx);
        return idx;
    };

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line[0] == '%') continue;
        std::istringstream iss(line);
        long long ru, rv;
        if (!(iss >> ru >> rv)) continue;
        if (ru == rv) continue;  // drop self-loops
        int a = get_id(ru), b = get_id(rv);
        if (a > b) std::swap(a, b);
        raw_a.push_back(a);
        raw_b.push_back(b);
    }
    in.close();
    const int n = static_cast<int>(id_map.size());

    // Dedup edges via sort of packed (a,b) keys.
    std::vector<int64_t> keys(raw_a.size());
    for (size_t i = 0; i < raw_a.size(); ++i)
        keys[i] = static_cast<int64_t>(raw_a[i]) * n + raw_b[i];
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    const int m = static_cast<int>(keys.size());

    std::vector<int> eu(m), ev(m);
    for (int i = 0; i < m; ++i) {
        eu[i] = static_cast<int>(keys[i] / n);
        ev[i] = static_cast<int>(keys[i] % n);
    }

    // --- Build CSR adjacency (sorted neighbour lists per node) ---
    std::vector<int> deg(n, 0);
    for (int i = 0; i < m; ++i) { deg[eu[i]]++; deg[ev[i]]++; }
    std::vector<int64_t> nbr_ptr(n + 1, 0);
    for (int v = 0; v < n; ++v) nbr_ptr[v + 1] = nbr_ptr[v] + deg[v];
    std::vector<int> nbr(nbr_ptr[n]);
    std::vector<int> nbr_eid(nbr_ptr[n]);
    {
        std::vector<int64_t> cursor(nbr_ptr.begin(), nbr_ptr.end() - 1);
        for (int i = 0; i < m; ++i) {
            int a = eu[i], b = ev[i];
            nbr[cursor[a]] = b; nbr_eid[cursor[a]] = i; cursor[a]++;
            nbr[cursor[b]] = a; nbr_eid[cursor[b]] = i; cursor[b]++;
        }
    }
    for (int v = 0; v < n; ++v) {
        int64_t s = nbr_ptr[v], e = nbr_ptr[v + 1];
        std::vector<int> idx(e - s);
        for (int64_t k = s; k < e; ++k) idx[k - s] = static_cast<int>(k - s);
        std::sort(idx.begin(), idx.end(),
                  [&](int x, int y) { return nbr[s + x] < nbr[s + y]; });
        std::vector<int> nbr_sorted(e - s), eid_sorted(e - s);
        for (size_t k = 0; k < idx.size(); ++k) {
            nbr_sorted[k] = nbr[s + idx[k]];
            eid_sorted[k] = nbr_eid[s + idx[k]];
        }
        std::copy(nbr_sorted.begin(), nbr_sorted.end(), nbr.begin() + s);
        std::copy(eid_sorted.begin(), eid_sorted.end(), nbr_eid.begin() + s);
    }
    const int d_max = n ? *std::max_element(deg.begin(), deg.end()) : 0;

    // --- Matula-Beck bucket peeling: O(n+m) degeneracy ordering ---
    int degeneracy = 0;
    std::vector<int> rank(n, -1);
    {
        int max_deg = d_max;
        std::vector<std::vector<int>> bucket(max_deg + 1);
        std::vector<int> cur_deg(deg);
        std::vector<int> pos_in_bucket(n), which_bucket(n);
        for (int v = 0; v < n; ++v) {
            bucket[cur_deg[v]].push_back(v);
            pos_in_bucket[v] = static_cast<int>(bucket[cur_deg[v]].size()) - 1;
            which_bucket[v] = cur_deg[v];
        }
        std::vector<bool> removed(n, false);
        int remaining = n;
        int d = 0;
        int r = 0;
        while (remaining > 0) {
            while (d <= max_deg && bucket[d].empty()) d++;
            if (d > max_deg) break;
            int v = bucket[d].back();
            bucket[d].pop_back();
            if (removed[v]) continue;
            removed[v] = true;
            rank[v] = r++;
            degeneracy = std::max(degeneracy, d);
            remaining--;
            for (int64_t k = nbr_ptr[v]; k < nbr_ptr[v + 1]; ++k) {
                int u = nbr[k];
                if (removed[u]) continue;
                int old_d = cur_deg[u];
                // Remove u from its current bucket (swap-with-last).
                auto& b = bucket[old_d];
                int p = pos_in_bucket[u];
                int last = b.back();
                b[p] = last;
                pos_in_bucket[last] = p;
                b.pop_back();
                cur_deg[u]--;
                bucket[cur_deg[u]].push_back(u);
                pos_in_bucket[u] = static_cast<int>(bucket[cur_deg[u]].size()) - 1;
                which_bucket[u] = cur_deg[u];
            }
            d = std::max(d - 1, 0);
        }
    }

    // --- Orient edges low-rank -> high-rank, group by source (out-adjacency) ---
    std::vector<int> out_deg(n, 0);
    std::vector<int> lo(m), hi(m);
    for (int i = 0; i < m; ++i) {
        int a = eu[i], b = ev[i];
        if (rank[a] < rank[b]) { lo[i] = a; hi[i] = b; }
        else { lo[i] = b; hi[i] = a; }
        out_deg[lo[i]]++;
    }
    std::vector<int64_t> out_ptr(n + 1, 0);
    for (int v = 0; v < n; ++v) out_ptr[v + 1] = out_ptr[v] + out_deg[v];
    std::vector<int> out_nbr(out_ptr[n]);
    std::vector<int> out_eid(out_ptr[n]);
    {
        std::vector<int64_t> cursor(out_ptr.begin(), out_ptr.end() - 1);
        for (int i = 0; i < m; ++i) {
            int64_t p = cursor[lo[i]]++;
            out_nbr[p] = hi[i];
            out_eid[p] = i;
        }
    }

    // --- Triangle counting: for each vertex x, intersect pairs of its
    // out-neighbours against the *full* adjacency of each other -- only
    // running counts are kept (no per-triangle storage). ---
    std::vector<int64_t> tri_count(m, 0);
    int64_t triangles2 = 0;  // sum of per-edge counts (each triangle counted 3x total across its 3 edges)
    for (int x = 0; x < n; ++x) {
        int64_t s = out_ptr[x], e = out_ptr[x + 1];
        for (int64_t i = s; i < e; ++i) {
            int y = out_nbr[i];
            int64_t ys = nbr_ptr[y], ye = nbr_ptr[y + 1];
            for (int64_t j = i + 1; j < e; ++j) {
                int w = out_nbr[j];
                // does y-w exist? binary search y's full adjacency for w
                auto it = std::lower_bound(nbr.begin() + ys, nbr.begin() + ye, w);
                if (it != nbr.begin() + ye && *it == w) {
                    int eid_xy = out_eid[i];
                    int eid_xw = out_eid[j];
                    int64_t pos = it - nbr.begin();
                    int eid_yw = nbr_eid[pos];
                    tri_count[eid_xy]++;
                    tri_count[eid_xw]++;
                    tri_count[eid_yw]++;
                    triangles2 += 3;
                }
            }
        }
    }
    const int64_t triangles = triangles2 / 3;

    int64_t w_max = 0;
    for (int i = 0; i < m; ++i) {
        int64_t w = static_cast<int64_t>(deg[eu[i]]) + deg[ev[i]] - 2 - 2 * tri_count[i];
        if (w > w_max) w_max = w;
    }

    // |Wset| = number of *induced* wedges: paths (u,v,w) with {u,v},{v,w} in
    // E but {u,w} NOT in E (paper's definition, the manuscript) -- i.e.
    // wedges left open, not closed into a triangle. sum_v C(deg(v),2) counts
    // every 2-path including closed ones, so subtract the 3 wedges each
    // triangle closes.
    int64_t total_wedges = 0;
    for (int v = 0; v < n; ++v) {
        int64_t d = deg[v];
        total_wedges += d * (d - 1) / 2;
    }
    const int64_t induced_wedges = total_wedges - 3 * triangles;

    // Average edge clustering coefficient: for edge e=(u,v), ECC(e) =
    // triangles(e) / (min(deg(u),deg(v)) - 1), the fraction of the maximum
    // possible common neighbours of u,v that actually close a triangle
    // (Radicchi et al. 2004); averaged over all edges.
    double sum_ecc = 0.0;
    for (int i = 0; i < m; ++i) {
        int64_t denom = std::min(deg[eu[i]], deg[ev[i]]) - 1;
        if (denom > 0) sum_ecc += static_cast<double>(tri_count[i]) / static_cast<double>(denom);
    }
    const double avg_edge_clustering = m > 0 ? sum_ecc / m : 0.0;

    auto t1 = Clock::now();
    double runtime_s = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "{"
              << "\"dataset\":\"" << dataset << "\","
              << "\"n\":" << n << ","
              << "\"m\":" << m << ","
              << "\"degeneracy\":" << degeneracy << ","
              << "\"d_max\":" << d_max << ","
              << "\"triangles\":" << triangles << ","
              << "\"wedges\":" << induced_wedges << ","
              << "\"w_max\":" << w_max << ","
              << "\"c\":" << avg_edge_clustering << ","
              << "\"runtime_s\":" << runtime_s
              << "}" << std::endl;
    return 0;
}
