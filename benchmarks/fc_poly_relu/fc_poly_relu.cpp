#include "fheco/fheco.hpp"
using namespace std;
using namespace fheco;
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../global_variables.hpp"

// Fully-connected layer with polynomial (square) activation
// W[m][d] = ((m*3 + d*7 + 11) % 5) - 2
// bias[m]  = ((m*5 + 1) % 3) - 1
// linear_m = bias[m] + sum_d W[m][d] * x_d
// y_m      = linear_m * linear_m
void fhe(int D) {
  int M = D;
  vector<Ciphertext> x(D);
  for (int d = 0; d < D; d++)
    x[d] = Ciphertext("x_" + to_string(d));

  for (int m = 0; m < M; m++) {
    int bias = ((m * 5 + 1) % 3) - 1;

    // Accumulate first non-zero term (bias or weighted input)
    bool have_acc = false;
    Ciphertext acc(Plaintext(0)); // placeholder; replaced on first use

    // Try bias first
    if (bias != 0) {
      acc = Ciphertext(Plaintext(bias));
      have_acc = true;
    }

    for (int d = 0; d < D; d++) {
      int w = ((m * 3 + d * 7 + 11) % 5) - 2;
      if (w == 0) continue;
      Ciphertext term = w * x[d];
      if (!have_acc) {
        acc = term;
        have_acc = true;
      } else {
        acc = acc + term;
      }
    }

    // If all weights and bias are zero, output is zero
    if (!have_acc) {
      Ciphertext zero(Plaintext(0));
      zero.set_output("out_" + to_string(m));
    } else {
      Ciphertext y = acc * acc;
      y.set_output("out_" + to_string(m));
    }
  }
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
