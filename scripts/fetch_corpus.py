"""Download and clean the pinned Kubernetes documentation pages (CC BY 4.0)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import httpx

from grounded_rag.corpus import clean_markdown

COMMIT = "ee8a16e892f40c5da58832f70c85c5cc31f852ca"
RAW = f"https://raw.githubusercontent.com/kubernetes/website/{COMMIT}/content/en/docs/concepts/"
PAGES = """
configuration/configmap configuration/secret configuration/manage-resources-containers
scheduling-eviction/assign-pod-node scheduling-eviction/taint-and-toleration
scheduling-eviction/pod-priority-preemption scheduling-eviction/node-pressure-eviction
scheduling-eviction/topology-spread-constraints scheduling-eviction/api-eviction
services-networking/service services-networking/ingress services-networking/network-policies
services-networking/dns-pod-service services-networking/endpoint-slices storage/persistent-volumes
storage/storage-classes storage/dynamic-provisioning storage/volume-snapshots
storage/ephemeral-volumes workloads/controllers/deployment workloads/controllers/replicaset
workloads/controllers/statefulset workloads/controllers/daemonset workloads/controllers/job
workloads/controllers/cron-jobs workloads/controllers/ttlafterfinished
workloads/autoscaling/horizontal-pod-autoscale workloads/pods/pod-lifecycle
workloads/pods/init-containers workloads/pods/sidecar-containers workloads/pods/disruptions
workloads/pods/pod-qos workloads/pods/probes workloads/pods/ephemeral-containers
""".split()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/corpus"))
    out: Path = parser.parse_args().out
    (out / "docs").mkdir(parents=True, exist_ok=True)
    entries = []
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for page in PAGES:
            response = client.get(f"{RAW}{page}.md")
            response.raise_for_status()
            title, text = clean_markdown(response.text)
            doc_id = page.rsplit("/", 1)[1]
            (out / "docs" / f"{doc_id}.md").write_text(text, encoding="utf-8")
            entries.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "url": f"https://kubernetes.io/docs/concepts/{page}/",
                    "source_path": f"content/en/docs/concepts/{page}.md",
                    "license": "CC BY 4.0",
                    "retrieved": dt.date.today().isoformat(),
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
    manifest = {
        "source": "https://github.com/kubernetes/website",
        "commit": COMMIT,
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "The Kubernetes Authors",
        "modifications": "Hugo shortcodes, comments, link targets and 'What's next' lists removed.",
        "documents": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} documents to {out}")


if __name__ == "__main__":
    main()
