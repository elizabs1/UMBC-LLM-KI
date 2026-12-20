# LLM Knowledge Infusion Comparison

Utilizing RMM with knowledge infusion specifically direct document infusion to strengthen LLM's ability to have long form conversations with users. Reference [In Prospect and Retrospect: Reflective Memory Management for Long-term Personalized Dialogue Agents by Tan et al.](https://aclanthology.org/2025.acl-long.413.pdf) for the architecture of RMM with comparison between 2 different LLMs to see if their performance is better or worse. Tested only on Gemini-Flash-3.5 and ChatGPT Luna. Currently has shallow, semi-shallow, and deep knowledge infusions but unable to test currently since it is being API rate limited with the rate limiter not functioning as intended so will reduce the amount of prompts that are sent to the LLM.

You first need to set up a python environment to install the required pip installs and using Multi-Session Chat dataset from ParlAI that utilizes it as memory history and referencing the RMM's paper as the example prompt. Ensure that you are using Python 3.13 or 3.10 version for this.

Inside the base directory run for Linux into the terminal:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To create an environment inside base directory for Windows run into the terminal:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Afterwards you will run the command `pip install -r requirements.txt` which will run through and pip install all the necessary libraries needed for this project.

For running the jupyter notebook, testing was done on Google Collab where executing both models will take some time where each line should be run sequentially. Headers are present at each section that explain briefly what this section of the code does. There are also additional statements within the code itself that inform user what session they are on. There is also hard limit that will prevent it from being rate limited which it will cut off immediately once it reaches it.
