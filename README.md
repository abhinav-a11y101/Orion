# Orion 1.2

**Next-generation on-premise AI assistant.**

Orion provides a web browser interface to interact with a conversational AI and add-on functions. Rather than accessing a cloud-hosted AI service (for which you would pay), Orion runs its AI model on your own computer.

Orion 1.2 has been fine-tuned from Qwen3.5-4B. It supports local (including CPU-only) inference on Windows computers.

## Source code version

> **Note:** This version does **not** include the original fine-tuned model or data. To run Orion, you can use a suitable chat model in GGUF format. Separately, the original Orion model will need to be released (after appropriate privacy checks) to allow it to be run.

## Features

| Feature | Description |
| --- | --- |
| **Chat** | Chat with Orion, with streamed responses. Optionally activate a thinking mode. |
| **Memory** | Store information to reuse across multiple sessions. |
| **Skills** | Create new functions by producing simple Markdown files. |
| **Research** | Search text files (TXT, Markdown and text-based PDFs) on your computer. |
| **Analyse** | Upload CSV, TSV and XLSX files for statistical analysis using pandas. |
| **Vision** | Ask questions about images using a suitable vision projector. |
| **Voice** | Optionally convert text to and from speech using faster-whisper and Piper. |
| **Imagery** | Optionally generate images using stable-diffusion.cpp. |

Once set up, Orion operates locally. Additional functionality (vision, voice and imagery) requires separate files and software to be installed. Initial setup does require internet connectivity.

## Getting started

### Requirements

- Windows 10 or 11 (startup scripts are Windows `.bat` files).
- Python 3.13 recommended (optional modules may not be compatible with all versions of Python).
- A suitable Windows version of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases).
- A suitable GGUF-format chat model (ideally Qwen3.5-4B to most closely replicate original Orion behaviour).
- Sufficient computer RAM and storage capacity for your selected model. The original Orion 1.2 quantised model is approximately 2.6 GiB; extra RAM is used during model inference.

### 1. Download source code

Use either **Code → Download ZIP** from GitHub, or use Git to clone the source code. Extract the files into a convenient directory.

In this directory, install Orion’s core modules using:

~~~powershell
python -m pip install -r requirements.txt
~~~

To install optional modules (for analysing spreadsheets and for voice and vision):

~~~powershell
python -m pip install -r requirements_extras.txt
~~~

### 2. Set up the model engine

Download a suitable Windows version of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases). Extract both the executable and supporting DLL files into a subdirectory called `llama`.

Check that the file `llama/llama-server.exe` exists.

### 3. Add a model

Add one suitable GGUF chat model into the `models` subdirectory. Orion uses this to run the model. See, for example, [Qwen3.5-4B GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF).

**Note:** The original fine-tuned Orion model is not included in this version, so using another model will not exactly replicate the behaviour of fine-tuned Orion 1.2.

### 4. Start Orion

Double-click `start_orion.bat` to start the model engine (at `127.0.0.1:8080`) and open Orion’s web chat (on [localhost:7860](http://127.0.0.1:7860)).

Allow time for Orion to load the model. Then use the `/help` command to view the list of available functions. Finally, close both Orion and the model engine.

## Commands

| Command | Description |
| --- | --- |
| `/help` | Show available functions and skills |
| `/clear` | Clear chat |
| `/remember <information>` | Store information for later use |
| `/memories` | Show stored information |
| `/forget <number>` or `/forget all` | Remove stored information |
| `/explain <topic>` | Explain something in plain language |
| `/summarise <text>` or `/summarize <text>` | Summarise text |
| `/quiz <topic>` | Generate self-test questions |
| `/email <notes>` | Compose correspondence |
| `/humanise <text>` or `/humanize <text>` | Rephrase text in more natural language |
| `/research <question>` | Search through your own documents |
| `/analyse <question>` or `/analyze <question>` | Analyse spreadsheets attached to Orion |
| `/imagine <prompt>` | Generate images using the optional image function |

## Optional functions

| Function | How to set up |
| --- | --- |
| Research | Add text files (TXT, Markdown) and/or text PDFs to the `research` subdirectory. Non-text scanned PDFs are not supported. |
| Analyse | Install optional modules. Then attach CSV, TSV or XLSX files for analysis. |
| Vision | Add a suitable vision projector GGUF file matching your model to the `models/vision` subdirectory. Then restart Orion. |
| Voice | Install optional modules. The English version of the faster-whisper voice recognition module will be automatically downloaded the first time it is used. |
| Speech synthesis | Add a suitable Piper voice, in ONNX format, along with its associated JSON configuration file to the `voice` subdirectory. Then activate the **Speak replies** option. |
| Images | Add [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) and suitable image models (such as SD-Turbo) to the `imagine` subdirectory. |

**Note:** Optional functions have different download, system and licensing arrangements.

## Define a new function

Copy the `_TEMPLATE.md` file from the `skills` directory. Rename it and define a new, brief function for Orion. For example:

~~~markdown
---
name: brainstorm
command: /brainstorm
description: Produces ideas for a project.
---
Provide 5 differing ideas – each described in a single sentence.
~~~

Then restart Orion to recognise your new function.

## Directory structure

~~~text
orion_app.py        Web chat interface
orion_core.py       Handles interaction with models and invokes skills
orion_extras.py     Manages memory, analysis, vision, voice and imagery
skills/            Defines functions in Markdown format
convert/           Tools to merge adapters and convert models to GGUF format
models/            Contains locally stored models (AI and vision projector)
llama/             Runs model inference locally
research/          User-supplied documents
voice/             Optional voice recognition/synthesis modules
imagine/           Optional image modules and model
data/              Stores user-defined information
outputs/           Stores generated images and speech
run_eval.py        Evaluates models
eval_questions.txt Questions and guidance for evaluating models
~~~

## Evaluation

Whilst Orion is running, open a terminal window in the directory containing Orion. Then run:

~~~powershell
python run_eval.py
python run_eval.py --think
~~~

This produces a record (in CSV format) of Orion’s responses, together with times taken for these responses to be generated. A further empty column allows you to manually rate Orion’s performance.

Please note that these evaluations are for information purposes only. We do not make any assertions regarding Orion’s performance unless these have been independently tested.

## Model details

| Detail | Specification |
| --- | --- |
| Base model | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (using [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B)) |
| Fine-tuning | LoRA (rank 16, alpha 16) |
| Inference | llama.cpp and GGUF model |
| Original quantisation | Q4_K_M (4-bit) |
| Original fine-tuned model and adapter | Not supplied with this source code version |

Conversion tools are provided to allow reproduction of results if suitable externally sourced adapters become available after appropriate privacy checks.

## Privacy and caveats

By default Orion operates using a local computer-based server. Information (memories) is saved on your computer’s hard drive, but not encrypted. You control what information (documents, memories, etc.) is supplied to Orion. Ensure that Orion’s server remains set to only accept connections from your own computer – do not make it accessible from outside.

Whilst AI can provide useful information, occasionally it provides incorrect or partial information. Orion does not perform real-time internet searches. Instead, it searches information that you supply for research. Performance will depend upon the model used, together with any optional modules which are activated.

Private information (including chat logs, generated material, local models and memories) is not supplied with the public Orion source code.

## Future developments

- Further develop and test additional functions.
- Enhance ease of use and improve evaluation testing.
- Develop Orion 1.3 (the next version).
- Audit the fine-tuned model and data to prepare for a separate, privacy-checked release of the original Orion model.

We welcome suggestions for new features and improvements. Please use **Issues** to report issues or suggest new features. Alternatively, use **Pull requests** to propose changes.

## Licence

Original Orion application source code is available under the [MIT licence](LICENSE). The upstream Qwen3.5-4B model is available under Apache 2.0. Other third-party software (including model inference tools, voice and image models) continues to be provided under its own licences.

Orion benefits from the efforts of many, including the Qwen, Unsloth, llama.cpp, Gradio, pandas, faster-whisper, Piper and stable-diffusion.cpp teams.

---

**Orion – making on-premise AI easy to use.**
