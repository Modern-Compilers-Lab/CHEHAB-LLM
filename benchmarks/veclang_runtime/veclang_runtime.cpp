#include "fheco/fheco.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace fheco;

int main()
{
  try
  {
    const auto &func = Compiler::create_func("fhe", 1, 20, false, true);

    std::filesystem::create_directories("he");
    Compiler::format_vectorized_code(func, false);

    std::ofstream header_os("he/_gen_he_fhe.hpp");
    std::ofstream source_os("he/_gen_he_fhe.cpp");
    if (!header_os || !source_os)
      throw std::logic_error("failed to create generated HE output files");

    Compiler::gen_he_code(func, header_os, "_gen_he_fhe.hpp", source_os);
    std::cout << "veclang_codegen_success\n";
    return 0;
  }
  catch (const std::exception &exc)
  {
    std::cerr << "veclang_runtime_error: " << exc.what() << '\n';
    return 1;
  }
}

