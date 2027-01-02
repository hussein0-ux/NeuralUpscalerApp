#!/data/data/com.termux/files/usr/bin/bash
# Termux helper: push NeuralUpscaler to GitHub, wait for the Actions build, download the APK.
set -euo pipefail
WORKFLOW="build.yml"
ARTIFACT="NeuralUpscaler-apk"
APK_NAME="NeuralUpscaler.apk"
DEFAULT_REPO="NeuralUpscalerApp"
cmd="${1:-}"

link_repo() {
  local name="$1" owner url
  owner="$(gh api user --jq .login)"
  url="https://github.com/$owner/$name.git"
  if gh repo view "$owner/$name" >/dev/null 2>&1; then echo "Using existing GitHub repo $owner/$name"
  else echo "Creating private GitHub repo $owner/$name"; gh repo create "$owner/$name" --private; fi
  if git remote get-url origin >/dev/null 2>&1; then git remote set-url origin "$url"
  else git remote add origin "$url"; fi
}

case "$cmd" in
  setup)
    pkg update -y && pkg install -y git gh unzip termux-api; gh auth login
    if ! git config --global user.name >/dev/null 2>&1; then read -rp "Git user.name: " n; git config --global user.name "${n:-Dev}"; fi
    if ! git config --global user.email >/dev/null 2>&1; then read -rp "Git user.email: " e; git config --global user.email "${e:-dev@example.com}"; fi
    ;;
  push)
    name="${2:-$DEFAULT_REPO}"
    [ -d .git ] || git init -b main
    git branch -M main && git config core.fileMode false && gh auth setup-git && link_repo "$name"
    git add -A && git commit -m "Update NeuralUpscaler app" || echo "No new local changes to commit."
    git push -u origin main
    echo "Pushed. Build started: run 'bash termux-ship.sh apk' to fetch the APK."
    ;;
  apk)
    sha="$(git rev-parse HEAD 2>/dev/null || true)"; run_id=""
    for _ in $(seq 1 12); do
      if [ -n "$sha" ]; then run_id="$(gh run list --workflow="$WORKFLOW" --commit "$sha" --limit 1 --json databaseId --jq '.[0].databaseId // empty' 2>/dev/null || true)"; fi
      [ -n "$run_id" ] && break; sleep 5
    done
    if [ -z "$run_id" ]; then run_id="$(gh run list --workflow="$WORKFLOW" --limit 1 --json databaseId --jq '.[0].databaseId')"; fi
    echo "Watching run $run_id ..."; gh run watch "$run_id" --exit-status
    rm -rf apk-out && gh run download "$run_id" --name "$ARTIFACT" --dir apk-out
    APK_DL_PATH="$(find apk-out -name '*.apk' | head -n1)"
    mkdir -p ~/storage/downloads 2>/dev/null || true
    if [ -d ~/storage/downloads ]; then
      cp "$APK_DL_PATH" "$HOME/storage/downloads/$APK_NAME"
      echo "Saved to Downloads/$APK_NAME. Open it from the Files app to install."
      command -v termux-open >/dev/null && termux-open "$HOME/storage/downloads/$APK_NAME" || true
    fi
    ;;
esac
