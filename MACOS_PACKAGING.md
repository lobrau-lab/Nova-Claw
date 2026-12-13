# macOS Packaging, Code Signing, Notarization & Key Hygiene

## 1. Ed25519 License Key Hygiene (Mandatory)
- **Public key (`EMBEDDED_PUBLIC_KEY_B64`)**: Embedded in `core/licensing.py`. Safe to ship inside the app bundle.
- **Private signing key**: **NEVER** commit to Git, store in `~/.deepclaw`, or include inside `.app` / `.dmg` / `.pkg` artifacts. Keep it on an offline or encrypted admin volume (e.g., `~/Keys/nova_ed25519.key` with `chmod 600`).
- Generate a production keypair outside the repo:
  ```zsh
  ./venv/bin/python scripts/license_admin.py keygen --out-private ~/Keys/nova_ed25519.key
  ```
- Copy the printed `embedded_public_key_b64` into `core/licensing.py` (`EMBEDDED_PUBLIC_KEY_B64`).
- Issue a license offline:
  ```zsh
  ./venv/bin/python scripts/license_admin.py issue --private-key ~/Keys/nova_ed25519.key --holder "Acme Studio" --tier small_business --days 365 --grace-days 14 --out ~/.deepclaw/license.json
  ```

## 2. Hardened Runtime Code Signing (`codesign`)
When bundling Nova-Claw as a macOS `.app` or standalone binary:
- Sign all Mach-O binaries and `.dylib` / `.so` extensions inside-out (inner libraries first, outer `.app` bundle last) using a **Developer ID Application** certificate:
  ```zsh
  codesign --force --options runtime --timestamp --sign "Developer ID Application: <Your Name> (<TEAM_ID>)" path/to/NovaClaw.app
  ```
- Verify signature and hardened runtime before notarizing:
  ```zsh
  codesign --verify --deep --strict --verbose=2 path/to/NovaClaw.app
  spctl --assess --type execute --verbose path/to/NovaClaw.app
  ```
- Required entitlements (only if needed by your bundle): `com.apple.security.cs.allow-jit` / `com.apple.security.cs.disable-library-validation` if loading Homebrew Python/MLX shared libraries. Never bundle `~/.deepclaw` or private keys.

## 3. Notarization & Stapling (`notarytool` + `stapler`)
1. Archive the signed `.app` (or `.dmg` / `.pkg`):
   ```zsh
   ditto -c -k --keepParent path/to/NovaClaw.app NovaClaw.zip
   ```
2. Submit to Apple Notary Service (using a stored keychain profile `notary-profile`):
   ```zsh
   xcrun notarytool submit NovaClaw.zip --keychain-profile "notary-profile" --wait
   ```
3. Staple the notarization ticket so Gatekeeper verifies **offline**:
   ```zsh
   xcrun stapler staple path/to/NovaClaw.app
   ```

## 4. Privacy & Telemetry Default
- Offline license verification emits **zero network requests** and **zero telemetry** by default.
- License status is informational only (`Optional commercial license status: ...`) and never gates features.
