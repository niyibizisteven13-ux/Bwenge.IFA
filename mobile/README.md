# Esoko Mobile Local AI

This folder contains starter code for running Esoko AI directly on Android or iOS with a local GGUF model.

It is not a full native app yet. It is the bridge layer that a native shell can use:

```txt
Native Chat UI
  -> OnDeviceAiEngine / LocalAiViewModel
  -> GGUF model in device storage
  -> streamed markdown response
```

## Model Setup

Prepare a model manifest from the desktop repo:

```bash
npm run mobile:model -- --model C:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf --name qwen2.5-1.5b
```

Optional copy into this repo for testing only:

```bash
npm run mobile:model -- --model C:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf --name qwen2.5-1.5b --copy
```

Do not bundle copied models into a production app installer.

## Android

Use `mobile/android/OnDeviceAiEngine.kt` as the repository/service class behind your chat screen.

Responsibilities:

- load GGUF model from app storage
- stream response chunks
- keep model lifecycle safe
- close native memory when the app exits

## iOS

Use `mobile/ios/LocalAiViewModel.swift` as the SwiftUI view model starting point.

Responsibilities:

- load GGUF model from app Documents storage
- stream generated text into `chatLog`
- keep model/context pointers scoped and freed

## Mobile Prompt Contract

The mobile app should build prompts like this:

```txt
system: Esoko AI local private assistant...
memory: compact user preferences and learned facts
conversation: last N turns
user: current message
assistant:
```

Keep the system prompt short. On mobile, context is expensive.
