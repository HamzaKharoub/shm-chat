#!/bin/bash
# Copies every script of the repository into ONE flat working folder.
# The scripts import each other (for example "import eval_retrieval as E") and the Slurm jobs
# run "python <script>.py" from one folder, so they must sit side by side when they are run.
#   bash setup_workdir.sh [target folder]      default target: ./work
# Then put the data files (see data/README.md) into the same folder.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="${1:-$HERE/work}"
mkdir -p "$TARGET"
find "$HERE" -path "$HERE/work" -prune -o -path "$TARGET" -prune -o \
     -type f \( -name "*.py" -o -name "*.sh" \) ! -name "setup_workdir.sh" -print \
  | while read -r f; do cp -p "$f" "$TARGET/"; done
cp -p "$HERE/6_final_configuration/final_config.txt" "$HERE/6_final_configuration/final_files.sha256" "$TARGET/"
echo "Scripts copied to $TARGET"
echo "Check the frozen files:  (cd \"$TARGET\" && sha256sum -c final_files.sha256)"
echo "Note: the Slurm jobs run 'cd ~/sppchat'; change that line or use ~/sppchat as the target."
