#!/bin/bash

set -e

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

download() {
    local url="$1"
    local filename="$2"
    local target="$RAW_DIR/$filename"
    
    if [ -f "$target" ]; then
        echo "[SKIP] $filename already exists"
        return
    fi
    
    echo "[DOWNLOADING] $filename ..."
    curl -L -o "$target" "$url" --retry 3 --retry-delay 2 -s --show-error
    
    if [ -f "$target" ] && [ -s "$target" ]; then
        echo "[OK] $filename ($(du -h "$target" | cut -f1))"
    else
        echo "[FAIL] $filename — download may have failed"
        rm -f "$target"
    fi
}

echo "============================================"
echo "Downloading 20 papers into $RAW_DIR/"
echo "============================================"
echo ""

echo "--- SQ1: Agentic RL Algorithms ---"

download "https://arxiv.org/pdf/2509.02547" "survey_2025.pdf"

download "https://arxiv.org/pdf/2505.10978" "gigpo_2025.pdf"

download "https://arxiv.org/pdf/2402.03300" "grpo_2024.pdf"

download "https://arxiv.org/pdf/2503.14476" "dapo_2025.pdf"

download "https://arxiv.org/pdf/2503.09516" "searchr1_2025.pdf"

echo ""
echo "--- SQ3: Empirical Findings (Agent Training in Environments) ---"

download "https://arxiv.org/pdf/2210.03629" "react_2023.pdf"

download "https://arxiv.org/pdf/2303.11366" "reflexion_2023.pdf"

download "https://arxiv.org/pdf/2408.07199" "agentq_2024.pdf"

download "https://arxiv.org/pdf/2402.19446" "archer_2024.pdf"

download "https://arxiv.org/pdf/2502.01600" "loop_2025.pdf"

download "https://arxiv.org/pdf/2503.15478" "sweetrl_2025.pdf"

download "https://arxiv.org/pdf/2411.02337" "webrl_2024.pdf"

download "https://arxiv.org/pdf/2406.11896" "digirl_2024.pdf"

echo ""
echo "--- SQ2: Benchmarks & Protocols ---"

download "https://arxiv.org/pdf/2307.13854" "webarena_2024.pdf"

download "https://arxiv.org/pdf/2310.06770" "swebench_2024.pdf"

download "https://arxiv.org/pdf/2404.07972" "osworld_2024.pdf"

echo ""
echo "--- SQ5: Evaluation Critique ---"

download "https://arxiv.org/pdf/2507.02825" "abc_benchmark_2025.pdf"

echo ""
echo "--- SQ4: Safety & Reliability ---"

download "https://arxiv.org/pdf/2402.06627" "icrh_2024.pdf"

download "https://arxiv.org/pdf/2412.14470" "agent_safetybench_2024.pdf"

download "https://cdn.openai.com/papers/practices-for-governing-agentic-ai-systems.pdf" "governing_agentic_2023.pdf"

echo ""
echo "============================================"
echo "Download complete!"
echo "Files in $RAW_DIR/:"
ls -lh "$RAW_DIR/"*.pdf 2>/dev/null | wc -l
echo "PDF files downloaded."
echo "============================================"
