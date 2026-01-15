# Auto-RAG Guardrail System for Responsible AI Deployment

## Overview
A Multi-Agent System that continuously audits, remembers, and improves
Retrieval-Augmented Generation (RAG) pipelines using Qdrant as a
persistent, multimodal memory layer.

## Societal Motivation
Unreliable AI outputs cause misinformation, unsafe decisions, and loss
of public trust. This system acts as a guardrail to ensure evidence-
grounded, explainable AI responses.

## Core Capabilities
- Multimodal semantic retrieval
- Long-term memory with evolution
- Evidence-based recommendations
- Hallucination prevention

## Architecture
See `docs/architecture.md`

## Agents
- Ingestion Agent
- Retrieval Audit Agent
- Drift Detection Agent
- Recommendation Agent
- Learning Agent

## Running Locally
```bash
docker-compose up --build
