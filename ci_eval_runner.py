# ci_eval_runner.py
from dotenv import load_dotenv
load_dotenv()

import sys
import re
import time
from src.pipeline import FreeProductionRAG

# -------------------------------------------------------------
# PRODUCTION REGRESSION TARGETS (SLA GATES)
# -------------------------------------------------------------
LATENCY_P95_LIMIT_MS = 4500.0  # Maximum allowed time for end-to-end response
MIN_CITATION_COMPLIANCE = 1.0  # 100% strict enforcement for life-safety documentation

def run_automated_regression_suite():
    print("====================================================")
    print("🚀 STARTING PRODUCTION RAG REGRESSION TESTING SUITE")
    print("====================================================")
    
    try:
        rag_pipeline = FreeProductionRAG()
    except Exception as e:
        print(f"❌ CRITICAL REGRESSION: Pipeline initialization failed: {str(e)}")
        sys.exit(1)

    # Golden Test Set for Cospas-Sarsat Evaluation Matrix
    golden_dataset = [
        {
            "query": "What is the primary operational frequency band for Cospas-Sarsat distress beacons?",
            "keywords": ["406"]
        },
        {
            "query": "What is the core role of a Mission Control Center or MCC in routing alerts?",
            "keywords": ["mcc", "lut", "rcc", "route", "distribute", "receive"]
        }
    ]

    total_tests = len(golden_dataset)
    failed_assertions = 0
    latencies = []

    print(f"📋 Loaded {total_tests} Golden Test Cases for Evaluation.\n")

    for idx, test_case in enumerate(golden_dataset, 1):
        print(f"🧪 [Test {idx}/{total_tests}] Query: '{test_case['query']}'")
        
        try:
            # Execute active pipeline tracking metrics
            metrics = rag_pipeline.run(test_case["query"])
            answer = metrics["answer"]
            latency = metrics["latency_ms"]
            latencies.append(latency)
            
            print(f"     ⏱️ Latency: {latency:.2f} ms")
            print(f"     🤖 Response: {answer[:120].strip()}...")
            
            # --- GATE 1: Citation Enforcement Rule Validation ---
            # Check for standard bracketed citation format: [Doc ID: X]
            citation_pattern = r"\[Doc ID: \d+\]"
            has_citation = bool(re.search(citation_pattern, answer))
            is_insufficient_context = "INSUFFICIENT_CONTEXT_ERROR" in answer
            
            if not has_citation and not is_insufficient_context:
                print("     ❌ FAIL: Citation compliance breach. Facts generated without [Doc ID: X] markers.")
                failed_assertions += 1
                continue
            else:
                print("     ✅ Citation Check passed.")

            # --- GATE 2: Ground Truth Keyword Validation ---
            # Checks if the LLM output is grounded in context by expecting target keywords
            if not is_insufficient_context:
                matched_keywords = [kw for kw in test_case["keywords"] if kw.lower() in answer.lower()]
                if not matched_keywords:
                    print(f"     ❌ FAIL: Fact verification fallback. Expected matching terms: {test_case['keywords']}")
                    failed_assertions += 1
                    continue
                else:
                    print(f"     ✅ Grounding Verification check passed.")
            else:
                print("     ⚠️ Context Insufficient for case. Bypassing grounding check.")

        except Exception as e:
            print(f"     ❌ FAIL: Pipeline execution crashed during runtime validation: {str(e)}")
            failed_assertions += 1

    # -------------------------------------------------------------
    # STATISTICAL METRICS SUMMARY & CI EVALUATION BALANCING
    # -------------------------------------------------------------
    print("\n====================================================")
    print("📊 PERFORMANCE AND QUALITY EVALUATION REPORT")
    print("====================================================")
    
    if not latencies:
        print("❌ CRITICAL: No test latency data collected. Build failed.")
        sys.exit(1)
        
    avg_latency = sum(latencies) / len(latencies)
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) > 1 else latencies[0]
    
    print(f"📈 Average Processing Speed  : {avg_latency:.2f} ms")
    print(f"📈 p95 Latency Metric Tracker : {p95_latency:.2f} ms [Limit: {LATENCY_P95_LIMIT_MS} ms]")
    print(f"📈 Integrity Failure Count   : {failed_assertions} broken assertions found.")
    
    # Evaluate Hard Latency SLAs
    if p95_latency > LATENCY_P95_LIMIT_MS:
        print(f"🚨 REGRESSION DETECTED: p95 latency breached strict SLA caps ({p95_latency:.2f}ms > {LATENCY_P95_LIMIT_MS}ms).")
        sys.exit(1)

    # Evaluate Hard Quality Constraints
    if failed_assertions > 0:
        print(f"🚨 REGRESSION DETECTED: {failed_assertions} test conditions failed validation.")
        sys.exit(1)

    print("🎉 ALL PRODUCTION QUALITY AND TIME METRICS PASSED REGRESSION TESTING GATES.")
    sys.exit(0)

if __name__ == "__main__":
    run_automated_regression_suite()
