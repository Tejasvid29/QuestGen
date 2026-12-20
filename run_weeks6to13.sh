#!/bin/bash
# Weeks 6-13 in order. Every step caches its LLM calls in runs/, so after a Groq daily-token cap ("Rerun later")
# just run this again: finished calls are not repeated. Needs GROQ_API_KEY and the Week 1/3/5/10 files.
set -e
P=${PYTHON:-.venv/bin/python}
$P week6.py run && $P week6.py compare
$P week7.py run && $P week7.py report
$P week8.py run && $P week8.py report
$P week9.py structural && $P week9.py judge && $P week9.py attach
$P week11.py run && $P week11.py compare
$P week12.py run && $P week12.py report
$P week13.py build && $P week13.py test
