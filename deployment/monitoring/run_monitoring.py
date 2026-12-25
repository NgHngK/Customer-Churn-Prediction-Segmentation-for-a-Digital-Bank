"""Run the monitoring checks on the simulated 2026 batches.

Run from the deployment folder:
    python -m monitoring.run_monitoring

Writes one Evidently HTML report per month and summary.json to monitoring/reports/.
"""
import json
import time
from datetime import datetime, timezone

from core import config
from core.scoring import get_scorer
from monitoring.monitor import baseline_metrics, evaluate_batch
from monitoring.simulate import build_batches


def run(reports_dir=config.REPORTS_DIR, verbose=True):
    reports_dir.mkdir(parents=True, exist_ok=True)
    scorer = get_scorer()
    test = scorer.customers[scorer.customers['split'] == 'test']
    batches = []
    for batch_id, name, description, data in build_batches(test):
        started = time.time()
        report = f'drift_report_{batch_id}.html'
        result = evaluate_batch(data, reports_dir / report)
        result.update(batch=batch_id, scenario=name, description=description, report=report)
        batches.append(result)
        if verbose:
            perf = result.get('performance', {})
            print(f"{batch_id} {name:<32} {result['status']:<8} drift {result['drift_share']:.0%}  "
                  f"score PSI {result['score_psi']:.3f}  AUC {perf.get('roc_auc', float('nan')):.3f}  "
                  f"recall {perf.get('recall', float('nan')):.3f}  ({time.time() - started:.1f}s)")

    summary = {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'model_version': config.MODEL_VERSION,
        'reference': 'training customers (8,000)',
        'baseline_metrics': baseline_metrics(scorer),
        'thresholds': config.load_thresholds(),
        'batches': batches,
    }
    (reports_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    run()
