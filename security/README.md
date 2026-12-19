# Hospital quarantine hook

This is a fail-closed response hook, not a breach detector. A trusted central security monitor must write one JSON incident file per alert into `security/incidents/`. Do not let a potentially compromised hospital host write to this central folder directly; forward alerts from an authorized EDR/SIEM or operator-controlled channel.

## Requirements

- Use Flower deployment mode with TLS and CLI-managed SuperNode authentication enabled on the SuperLink (`--enable-supernode-auth`).
- Register each hospital's unique SuperNode public key and enter the resulting Flower node ID in `quarantine_config.json`.
- Set `superlink_profile` to the TLS profile name in `%USERPROFILE%\.flwr\config.toml`; that profile must trust the SuperLink CA certificate.
- Start the controller from the activated project `.venv`, so `flwr` is on `PATH`.

## Incident marker

Create a uniquely named file such as `security/incidents/incident-2026-001.json`:

```json
{
  "incident_id": "incident-2026-001",
  "center_id": 2,
  "reason": "Trusted endpoint monitor reported host compromise"
}
```

The directory is the trigger. Keep it writable only by the trusted monitor/response account.

## Dry run

First preview the revocation command without changing Flower access:

```powershell
python security\quarantine_controller.py --once
```

## Apply and watch

After checking the mapped node ID and incident, run the controller in another PowerShell window:

```powershell
python security\quarantine_controller.py --watch --apply
```

When it sees an incident file, it runs `flwr supernode unregister <node-id> <profile>` and appends the outcome to `security/quarantine_audit.jsonl`. This revocation is permanent for that key; rejoining requires a new key pair and registration. The current strategy requires all four active hospitals, so a quarantine will fail closed and may pause the current training run until it is stopped/reconfigured for the remaining hospitals.

## Scope

The hook revokes a node's ability to make Flower requests. It does not detect compromise, erase data already on a hospital, or guarantee termination of an in-flight task. A monitor must send the incident signal. Flower documents that unregistering prevents future and ongoing participation and requires a new key to reconnect.
