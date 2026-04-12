#!/usr/bin/env python3
"""Helper script to complete Claude CLI OAuth login by feeding the code
into the interactive prompt via a pseudo-terminal.

Usage:
  1. Run: python3 scripts/claude_auth_helper.py
  2. It starts `claude auth login` and prints the auth URL.
  3. Open the URL in your browser, authorize, copy the code.
  4. Paste/type the code when this script asks for it.
  5. The script feeds the code into claude's interactive prompt.
"""

import os
import pty
import select
import sys
import time


def main():
    # Start claude auth login in a pseudo-terminal
    master_fd, slave_fd = pty.openpty()

    pid = os.fork()
    if pid == 0:
        # Child process: run claude auth login
        os.close(master_fd)
        os.setsid()
        os.dup2(slave_fd, 0)
        os.dup2(slave_fd, 1)
        os.dup2(slave_fd, 2)
        os.close(slave_fd)
        os.execvp("claude", ["claude", "auth", "login"])
        sys.exit(1)

    # Parent process
    os.close(slave_fd)

    print("=" * 60)
    print("Claude OAuth Login Helper")
    print("=" * 60)
    print()
    print("Waiting for claude auth login to print the URL...")
    print()

    # Read output from claude until we see the URL or a prompt for code
    collected = ""
    url_printed = False
    start = time.time()

    while time.time() - start < 60:
        ready, _, _ = select.select([master_fd], [], [], 1.0)
        if ready:
            try:
                data = os.read(master_fd, 4096).decode("utf-8", errors="replace")
            except OSError:
                break
            collected += data
            sys.stdout.write(data)
            sys.stdout.flush()

            if "claude.com" in collected and not url_printed:
                url_printed = True
                print()
                print("=" * 60)
                print(">>> Open the URL above in your browser.")
                print(">>> Authorize, then copy the code.")
                print("=" * 60)
                print()

            # Check if claude is waiting for input (code prompt)
            if url_printed and (":" in collected.split("\n")[-1] or
                                "code" in collected.lower().split("\n")[-1] or
                                time.time() - start > 10):
                break

    # Now ask user for the code
    print()
    code = input("Paste the OAuth code here and press Enter: ").strip()

    if not code:
        print("No code entered. Aborting.")
        os.close(master_fd)
        return

    # Send the code to claude's stdin via the pty
    os.write(master_fd, (code + "\n").encode("utf-8"))

    # Read remaining output
    time.sleep(3)
    while True:
        ready, _, _ = select.select([master_fd], [], [], 2.0)
        if not ready:
            break
        try:
            data = os.read(master_fd, 4096).decode("utf-8", errors="replace")
            sys.stdout.write(data)
            sys.stdout.flush()
        except OSError:
            break

    os.close(master_fd)
    os.waitpid(pid, 0)

    print()
    print("=" * 60)
    print("Done. Checking auth status...")
    os.system("claude auth status")


if __name__ == "__main__":
    main()
