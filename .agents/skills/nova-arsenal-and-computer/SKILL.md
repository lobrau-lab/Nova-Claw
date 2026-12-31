---
name: nova-arsenal-and-computer
description: Curated Kali-style defensive security & diagnostics arsenal (evr/nova_arsenal.py) and isolated Linux Agent Computer workstation provisioner (evr/agent_computer.py) for NOVA and Nova-Claw.
---

# NOVA Defensive Arsenal & Isolated Agent Computer

## 1. Curated Defensive Arsenal (`evr/nova_arsenal.py`)
Provides inventory and safe diagnostics across 7 Kali-style defensive categories (`network_audit`, `tls_dns_osint`, `web_link_shield`, `binary_forensics`, `code_and_supply_chain`, `crypto_integrity`, `incident_response`):

```bash
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py inventory
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py file-forensics /path/to/file
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py tls-inspect example.com
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py http-headers https://example.com
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py host-posture
python3 /Users/tk/projects/evr-universe/evr/nova_arsenal.py nmap-audit --target 127.0.0.1
```

**Authorization rule:** Active non-loopback scans require explicit operator authorization (`--authorized`).

## 2. Isolated Agent Computer (`evr/agent_computer.py`)
Provisions a dedicated, resource-capped (`4 vCPU`, `4 GB RAM`, `--cap-drop ALL`, `no-new-privileges`, air-gapped `--network none` by default) Linux workstation via `podman` or `docker`:

```bash
python3 /Users/tk/projects/evr-universe/evr/agent_computer.py status
python3 /Users/tk/projects/evr-universe/evr/agent_computer.py init
```
