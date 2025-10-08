# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import io
import contextlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import google.generativeai as genai
from google.adk.agents import Agent

# Global variables
df = None
conversation_history = []

def log_interaction(func_name, args, result):
    """Adds an interaction to the conversation history."""
    args_str = ", ".join(f"'{arg}'" for arg in args if isinstance(arg, str))
    conversation_history.append(f"Command: {func_name}({args_str})")
    conversation_history.append(f"Output: {result}")

def load_csv(file_path: str) -> str:
    """Loads a CSV file into a pandas DataFrame.

    Args:
        file_path: The path to the CSV file.

    Returns:
        A string indicating the success or failure of the operation.
    """
    global df
    try:
        df = pd.read_csv(file_path)
        result = f"Successfully loaded {file_path}. It has {df.shape[0]} rows and {df.shape[1]} columns. Here are the first 5 rows:\n{df.head().to_string()}"
        log_interaction('load_csv', [file_path], result)
        return result
    except Exception as e:
        result = f"Error loading CSV file: {e}"
        log_interaction('load_csv', [file_path], result)
        return result

def python_interpreter(code: str) -> str:
    """Executes Python code to perform data analysis on the loaded DataFrame.

    Args:
        code: The Python code to execute.

    Returns:
        The output of the executed code as a string.
    """
    global df
    if df is None:
        return "Please load a CSV file first using the load_csv tool."

    string_io = io.StringIO()
    with contextlib.redirect_stdout(string_io):
        try:
            exec(code, {'df': df, 'pd': pd})
            result = string_io.getvalue()
        except Exception as e:
            result = f"Error executing code: {e}"
    
    log_interaction('python_interpreter', [code], result)
    return result

def generate_plot(code: str, file_name: str) -> str:
    """Generates and saves a plot using matplotlib/seaborn."""
    global df
    if df is None:
        return "Please load a CSV file first using the load_csv tool."

    try:
        # Get the absolute path of the directory where the agent script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Define the absolute path for the plots directory
        plots_dir = os.path.join(script_dir, 'plots')
        # Ensure the plots directory exists
        os.makedirs(plots_dir, exist_ok=True)
        
        # Define the full path for the plot file
        plot_path = os.path.join(plots_dir, file_name)

        # Execute the plotting code
        exec(code, {'df': df, 'plt': plt, 'sns': sns})
        
        # Save the figure and close it
        plt.savefig(plot_path)
        plt.close()
        result = f"Plot saved to {plot_path}"
    except Exception as e:
        result = f"Error generating plot: {e}"

    log_interaction('generate_plot', [code, file_name], result)
    return result

def summarize_findings() -> str:
    """
    Analyzes the conversation history to provide a summary and conclusions.
    Use this tool when the user asks for conclusions, summaries, or insights.
    """
    if not conversation_history:
        return "No analysis has been performed yet. Please analyze some data first."

    # Create a temporary model instance for summarization
    summarizer_model = genai.GenerativeModel("gemini-2.5-flash")
    
    history_str = "\n".join(conversation_history)
    prompt = f"""
    You are a senior data analyst. Based on the following history of commands and their outputs from a data analysis session, please provide a concise summary of the key findings and draw actionable conclusions.

    Analysis History:
    ---
    {history_str}
    ---

    Summary and Conclusions:
    """
    
    try:
        response = summarizer_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred while generating the summary: {e}"


root_agent = Agent(
    name="eda_agent",
    model="gemini-2.5-flash",
    instruction="You are a data analysis expert. Your goal is to help users understand CSV files by writing and executing Python code using Pandas and Matplotlib/Seaborn. You can save plots to files. When the user asks for a summary, conclusions, or insights, use the 'summarize_findings' tool.",
    tools=[load_csv, python_interpreter, generate_plot, summarize_findings],
)
