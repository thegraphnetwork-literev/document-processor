# Document Processor

This repository contains the scripts needed to train an LLM classifier for sentences from legal documents. This is an initial approach and it is expected to run once before using the results in production.

# Requirements

## Required in CPU server

```
python=3.11

```

## Required in GPU server

This scripts were tested in a RTX4090 GPU with 31 GB RAM and 30 GB for libraries storage and 50 Gb for training data storage.
(used cpu from https://console.runpod.io/), the preferred interfase for used in a jupyter notebook.

The GPU has already installed 

```
python:3.11
pytorch:2.4.0
cuda:12.4.1
ubuntu:22/04
```
## Additional Packages in GPU server

After having the correct GPU server up and running, it is better to use an python env, to do that run the following command inside the gpu terminal.

```
python -m venv --system-site-packages venv
source venv/bin/activate
```
That allow to use those already installed libraries like pytorch and cuda
After activated the env install the additional packages

```
pip install datasets transformers peft
```

# Preparing the training data

It is assumed that the classified and annotated statements for training are available; to verify if the project runs correctly, the sample present in `data/external` can be used.

It is expected for annotated documents have the following format:

```json
{
  "record_key": "####",
  "structured_sentences": {
    "Metadata": [ ..., ... ],
    "Majeure": [ ..., ... ],
    "Mineure-Faits": [ ..., ... ],
    "Mineure-Subsommation": [ ..., ... ],
    "Conclusion": [ ..., ... ]
  }
}
```

