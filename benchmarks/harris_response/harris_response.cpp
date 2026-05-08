#include "fheco/fheco.hpp"
using namespace std;
using namespace fheco;
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../global_variables.hpp"

// Harris corner response:
// Ix(i,j) = Sobel-X filtered pixel
// Iy(i,j) = Sobel-Y filtered pixel
// Sxx, Syy, Sxy = 3x3 box sums of squared/cross gradients
// response = Sxx*Syy - Sxy*Sxy - (Sxx+Syy)*(Sxx+Syy)

static const int SOBEL_X[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
static const int SOBEL_Y[3][3] = { {-1, -2, -1}, {0, 0, 0}, {1, 2, 1} };

// Compute 3x3 Sobel response at pixel (i,j) using given kernel.
// Returns Ciphertext(Plaintext(0)) if all in-bounds kernel contributions are zero.
Ciphertext sobel_at(const vector<vector<Ciphertext*>> &inputs, int side,
                    int i, int j, const int kernel[3][3]) {
  vector<Ciphertext> terms;
  for (int u = 0; u < 3; u++) {
    for (int v = 0; v < 3; v++) {
      int w = kernel[u][v];
      if (w == 0) continue;
      int ii = i + u - 1;
      int jj = j + v - 1;
      if (ii < 0 || ii >= side || jj < 0 || jj >= side) continue;
      if (w == 1)
        terms.push_back(*inputs[ii][jj]);
      else if (w == -1)
        terms.push_back(Ciphertext(Plaintext(0)) - *inputs[ii][jj]);
      else
        terms.push_back(w * *inputs[ii][jj]);
    }
  }
  if (terms.empty())
    return Ciphertext(Plaintext(0));
  Ciphertext result = terms[0];
  for (size_t t = 1; t < terms.size(); t++)
    result = result + terms[t];
  return result;
}

void fhe(int side) {
  // Read inputs: in_i_j for i,j in [0,side)
  vector<vector<Ciphertext*>> inputs(side, vector<Ciphertext*>(side, nullptr));
  for (int i = 0; i < side; i++)
    for (int j = 0; j < side; j++)
      inputs[i][j] = new Ciphertext("in_" + to_string(i) + "_" + to_string(j));

  for (int oi = 0; oi < side; oi++) {
    for (int oj = 0; oj < side; oj++) {
      // Compute Sxx, Syy, Sxy as 3x3 box sums
      bool have_sxx = false, have_syy = false, have_sxy = false;
      Ciphertext Sxx(Plaintext(0)), Syy(Plaintext(0)), Sxy(Plaintext(0));

      for (int u = -1; u <= 1; u++) {
        for (int v = -1; v <= 1; v++) {
          int ni = oi + u;
          int nj = oj + v;
          if (ni < 0 || ni >= side || nj < 0 || nj >= side) continue;

          Ciphertext Ix = sobel_at(inputs, side, ni, nj, SOBEL_X);
          Ciphertext Iy = sobel_at(inputs, side, ni, nj, SOBEL_Y);

          Ciphertext ix_sq = Ix * Ix;
          Ciphertext iy_sq = Iy * Iy;
          Ciphertext ix_iy = Ix * Iy;

          if (!have_sxx) { Sxx = ix_sq; have_sxx = true; }
          else Sxx = Sxx + ix_sq;
          if (!have_syy) { Syy = iy_sq; have_syy = true; }
          else Syy = Syy + iy_sq;
          if (!have_sxy) { Sxy = ix_iy; have_sxy = true; }
          else Sxy = Sxy + ix_iy;
        }
      }

      // response = Sxx*Syy - Sxy*Sxy - (Sxx+Syy)*(Sxx+Syy)
      Ciphertext sum_trace = Sxx + Syy;
      Ciphertext response = Sxx * Syy - Sxy * Sxy - sum_trace * sum_trace;
      response.set_output("out_" + to_string(oi) + "_" + to_string(oj));
    }
  }

  for (int i = 0; i < side; i++)
    for (int j = 0; j < side; j++)
      delete inputs[i][j];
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
