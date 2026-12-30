#include <cstdlib>
#include <iostream>
#include <string>

void cmd(const std::string &command) {
  int status = std::system(command.c_str());
  if (status != 0) {
    std::cerr << "command returned non-zero exitcode\nwill exit with the exit "
                 "code the failed command returned";
    std::exit(status);
  }
}
