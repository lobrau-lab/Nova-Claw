---
name: nova-audio-fabric
description: TypeScript audio routing control plane (AudioFabric), AudioWorklet DSP (GainProcessor), and native macOS Swift CoreAudio bridge (NOVA-AUDIO-FABRIC).
---

# NOVA Audio Fabric

Located at `/Users/tk/projects/NOVA/NOVA-AUDIO-FABRIC/`:
- `packages/nova-audio-api/src/index.ts` — Typed public audio routing & device contracts (`AudioNode`, `AudioRoute`, `NativeAudioBinding`, `AudioMetrics`).
- `packages/nova-audio-control/src/audio-fabric.ts` — `AudioFabric` controller, `UnixSocketAudioBinding`, and `InMemoryAudioBinding`.
- `packages/nova-audio-dsp/src/gain-processor.ts` — `AudioWorkletProcessor` gain stage (`nova-gain`).
- `swift-bridge/` — Native macOS Swift 6 CoreAudio device enumerator (`nova-audio-bridge --enumerate`).

Run tests:
```bash
node --test /Users/tk/projects/NOVA/NOVA-AUDIO-FABRIC/tests/audio-fabric.test.ts
```
