#include "fheco/fheco.hpp"
using namespace std;
using namespace fheco;
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../global_variables.hpp"

// Single conv layer with 2 input channels, 3x3 kernels, same padding
// K0 = Sobel-X-like, K1 = Laplacian-like
// out[oi][oj] = sum_{c,u,v} K_c[u][v] * in_c[oi+u-1][oj+v-1]
void fhe(int side) {
  // Kernels: K[channel][u][v]
  int K[2][3][3] = {
    { {1, 0, -1}, {2, 0, -2}, {1, 0, -1} },   // K0: Sobel-X-like
    { {0, -1, 0}, {-1, 4, -1}, {0, -1, 0} }   // K1: Laplacian-like
  };

  // Read inputs: in_c_i_j for c in {0,1}, i,j in [0,side)
  vector<vector<vector<Ciphertext*>>> inputs(2,
    vector<vector<Ciphertext*>>(side, vector<Ciphertext*>(side, nullptr)));
  for (int c = 0; c < 2; c++)
    for (int i = 0; i < side; i++)
      for (int j = 0; j < side; j++)
        inputs[c][i][j] = new Ciphertext("in_" + to_string(c) + "_" + to_string(i) + "_" + to_string(j));

  // Compute output pixels
  for (int oi = 0; oi < side; oi++) {
    for (int oj = 0; oj < side; oj++) {
      // Collect all non-zero terms
      vector<Ciphertext> terms;
      for (int c = 0; c < 2; c++) {
        for (int u = 0; u < 3; u++) {
          for (int v = 0; v < 3; v++) {
            int w = K[c][u][v];
            if (w == 0) continue;
            int ii = oi + u - 1;
            int jj = oj + v - 1;
            if (ii < 0 || ii >= side || jj < 0 || jj >= side) continue;
            if (w == 1)
              terms.push_back(*inputs[c][ii][jj]);
            else if (w == -1)
              terms.push_back(Ciphertext(Plaintext(0)) - *inputs[c][ii][jj]);
            else
              terms.push_back(w * *inputs[c][ii][jj]);
          }
        }
      }

      Ciphertext out_pixel(Plaintext(0));
      if (!terms.empty()) {
        out_pixel = terms[0];
        for (size_t t = 1; t < terms.size(); t++)
          out_pixel = out_pixel + terms[t];
      }
      out_pixel.set_output("out_" + to_string(oi) + "_" + to_string(oj));
    }
  }

  // Clean up
  for (int c = 0; c < 2; c++)
    for (int i = 0; i < side; i++)
      for (int j = 0; j < side; j++)
        delete inputs[c][i][j];
}

void print_bool_arg(bool arg, const string &name, ostream &os) {
  os << (arg ? name : "no_" + name);
}

int main(int argc, char **argv) {
  bool vectorize_code = true;
  if (argc > 1) vectorize_code = stoi(argv[1]);
  int slot_count = 1;
  if (argc > 2) slot_count = stoi(argv[2]);
  int optimization_method = 0;
  if (argc > 3) optimization_method = stoi(argv[3]);
  int window = 0;
  if (argc > 4) window = stoi(argv[4]);
  bool call_quantifier = true;
  if (argc > 5) call_quantifier = stoi(argv[5]);
  bool cse = true;
  if (argc > 6) cse = stoi(argv[6]);
  bool const_folding = true;
  if (argc > 7) const_folding = stoi(argv[7]);

  if (cse) { Compiler::enable_cse(); Compiler::enable_order_operands(); }
  else { Compiler::disable_cse(); Compiler::disable_order_operands(); }
  if (const_folding) Compiler::enable_const_folding();
  else Compiler::disable_const_folding();

  chrono::high_resolution_clock::time_point t;
  chrono::duration<double, milli> elapsed;
  string func_name = "fhe";

  t = chrono::high_resolution_clock::now();
  if (vectorize_code) {
    const auto &func = Compiler::create_func(func_name, 1, 20, false, true);
    fhe(slot_count);
    string gen_name = "_gen_he_" + func_name;
    string gen_path = "he/" + gen_name;
    ofstream header_os(gen_path + ".hpp");
    if (!header_os) throw logic_error("failed to create header file");
    ofstream source_os(gen_path + ".cpp");
    if (!source_os) throw logic_error("failed to create source file");
    if (VECTORIZATION_ENABLED)
      Compiler::gen_vectorized_code(func, window, optimization_method);
    if (SIMPLIFICATION_ENABLED) {
      auto ruleset = Compiler::Ruleset::depth;
      auto rewrite_heuristic = trs::RewriteHeuristic::bottom_up;
      Compiler::compile(func, ruleset, rewrite_heuristic);
    }
    Compiler::gen_he_code(func, header_os, gen_name + ".hpp", source_os);
    elapsed = chrono::high_resolution_clock::now() - t;
    cout << elapsed.count() << " ms\n";
    if (call_quantifier) {
      util::Quantifier quantifier{func};
      quantifier.run_all_analysis();
      quantifier.print_info(cout);
    }
  } else {
    const auto &func = Compiler::create_func(func_name, slot_count, 20, false, true);
    fhe(slot_count);
    string gen_name = "_gen_he_" + func_name;
    string gen_path = "he/" + gen_name;
    ofstream header_os(gen_path + ".hpp");
    if (!header_os) throw logic_error("failed to create header file");
    ofstream source_os(gen_path + ".cpp");
    if (!source_os) throw logic_error("failed to create source file");
    if (SIMPLIFICATION_ENABLED) {
      auto ruleset = Compiler::Ruleset::depth;
      auto rewrite_heuristic = trs::RewriteHeuristic::bottom_up;
      Compiler::compile(func, ruleset, rewrite_heuristic);
    }
    Compiler::gen_he_code(func, header_os, gen_name + ".hpp", source_os);
    elapsed = chrono::high_resolution_clock::now() - t;
    cout << elapsed.count() << " ms\n";
    if (call_quantifier) {
      util::Quantifier quantifier{func};
      quantifier.run_all_analysis();
      quantifier.print_info(cout);
    }
  }
  return 0;
}
