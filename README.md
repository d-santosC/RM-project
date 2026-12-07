# Handwriting Recognition and Replication with Thymio
> **Course:** Mobile Robots (RM) — Master's in Informatics Engineering (MEI)
> **Institution:** Faculty of Sciences, University of Lisbon (Ciências ULisboa)
> **Instructor:** Prof. João Carvalho

---

## Project Overview
This project aims to develop an autonomous system where a *Thymio* mobile robot recognizes handwritten text captured via a webcam and physically replicates the identified characters by drawing trajectories on a sheet of paper.

---
## Team (Group G27)

* **Daniela Cafum** — 68059
* **João Azevedo** — 68049
* **Pedro Trindade** — 56342

---

## Repository structure

| folder | milestone |
|---|---|
| `writing_recognition.py`, `vlm_ocr/` | M1: handwriting recognition (Tesseract / local VLM) |
| `vectorize/` | M2: handwriting to pen strokes (`paths.json`, mm) |
| `robot_drawing/` | M3: Thymio drawing the strokes, localised by an overhead camera with ArUco markers, plus a simulator to test without the robot (see `robot_drawing/README.md`) |

