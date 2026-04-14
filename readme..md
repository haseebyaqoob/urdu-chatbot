# Tele-Tabeeb Voice Feedback Survey (Research Project)

This project is part of a **research initiative** on automated voice-based feedback systems for healthcare helplines, specifically the **1123 Tele-Tabeeb service**.

It collects customer feedback through **Urdu voice interaction**, converts speech to text using Whisper, and generates structured insights.

---

## Overview

- Users hear survey questions in Urdu (via gTTS)
- Responses are recorded through microphone
- Speech is transcribed using Whisper
- Answers are normalized (Yes/No/Maybe or ring categories)
- Data is stored and summarized (CSV + charts)

---

## Key Features

- Voice-based feedback collection  
- Urdu speech-to-text (Whisper)  
- Fuzzy matching (Urdu, Roman Urdu, English)  
- Automated summaries and visualization  
- Optional noise reduction  

---

## Questions

- 9 short satisfaction questions about call quality, agent behavior, and service usability  
- Responses mapped to:
  - Yes / No / Maybe  
  - Ring count categories  

---

## Setup

```bash
pip install openai-whisper sounddevice soundfile gTTS pygame python-Levenshtein numpy pandas matplotlib
pip install noisereduce
