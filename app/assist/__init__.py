"""Live dual-mode assistant: independent camera and microphone pipelines.

Video:  camera -> latest-frame slot -> FrameSampler -> YOLO / OCR / FastVLM -> descriptions, VQA, hazards
Audio:  microphone -> lossless ring buffer -> (VAD -> faster-whisper ASR) and (PANNs sound events) -> captions, alerts
Both feed AlertManager -> SpeechManager (VI mode) / UI alerts (Deaf mode).
"""
