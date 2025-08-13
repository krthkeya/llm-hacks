import os
import json
import time
from openai import OpenAI
from typing import Union, List
from dotenv import load_dotenv
load_dotenv()


def get_env_variable(var_name):
    """Fetch environment variable or return None if not set."""
    return os.getenv(var_name)

CALL_SLEEP = 1
clients = {}

def initialize_clients():
    """Dynamically initialize available clients based on environment variables."""
    try:
        gpt_api_key = get_env_variable('GPT_API_KEY')
        gpt_base_url = get_env_variable('BASE_URL_GPT')
        if gpt_api_key and gpt_base_url:
            clients['gpt'] = OpenAI(base_url=gpt_base_url, api_key=gpt_api_key)

        claude_api_key = get_env_variable('CLAUDE_API_KEY')
        claude_base_url = get_env_variable('BASE_URL_CLAUDE')
        if claude_api_key and claude_base_url:
            clients['claude'] = OpenAI(base_url=claude_base_url, api_key=claude_api_key)

        deepseek_api_key = get_env_variable('DEEPSEEK_API_KEY')
        deepseek_base_url = get_env_variable('BASE_URL_DEEPSEEK')
        if deepseek_api_key and deepseek_base_url:
            clients['deepseek'] = OpenAI(base_url=deepseek_base_url, api_key=deepseek_api_key)

        deepinfra_api_key = get_env_variable('DEEPINFRA_API_KEY')
        deepinfra_base_url = get_env_variable('BASE_URL_DEEPINFRA')
        if deepinfra_api_key and deepinfra_base_url:
            clients['deepinfra'] = OpenAI(base_url=deepinfra_base_url, api_key=deepinfra_api_key)

        if not clients:
            print("No valid API credentials found. Exiting.")
            exit(1)

    except Exception as e:
        print(f"Error during client initialization: {e}")
        exit(1)

initialize_clients()

def get_client(model_name):
    """Select appropriate client based on the given model name."""
    if 'gpt' in model_name or 'o1-'in model_name:
        client = clients.get('gpt') 
    elif 'claude' in model_name:
        client = clients.get('claude')
    elif 'deepseek' in model_name:
        client = clients.get('deepseek')
    elif any(keyword in model_name.lower() for keyword in ['llama', 'qwen', 'mistral', 'microsoft']):
        client = clients.get('deepinfra')
    else:
        raise ValueError(f"Unsupported or unknown model name: {model_name}")

    if not client:
        raise ValueError(f"{model_name} client is not available.")
    return client 

def read_prompt_from_file(filename):
    with open(filename, 'r') as file:
        prompt = file.read()
    return prompt

def read_data_from_json(filename):
    with open(filename, 'r') as file:
        data = json.load(file)
    return data

def parse_json(output):
    try:
        output = ''.join(output.splitlines())
        if '{' in output and '}' in output:
            start = output.index('{')
            end = output.rindex('}')
            output = output[start:end + 1]
        data = json.loads(output)
        return data
    except Exception as e:
        print("parse_json:", e)
        return None
    
def check_file(file_path):
    if os.path.exists(file_path):
        return file_path
    else:
        raise IOError(f"File not found error: {file_path}.")

import os
import json
from datetime import datetime

def save_llm_hit(messages, llm_response):
    """
    Saves a list and a string as a JSON file inside 'llm_hits' folder.
    - messages: Python list
    - llm_response: string
    Each call creates a new JSON file with a unique timestamp-based name.
    """
    folder_name = "llm_hits"
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    
    data = {
        "messages": messages,
        "llm_response": llm_response
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_name = f"{folder_name}/hit_{timestamp}.json"
    
    with open(file_name, "w") as f:
        json.dump(data, f, indent=4)
    
    print(f"Saved LLM hit to {file_name}")


def gemini_call(query):
    from openai import OpenAI
    client = OpenAI(
        api_key="AIzaSyDRYrAFPo1ddY33ONc2Zk7V9GNCFHYXs0M",
        base_url="https://generativelanguage.googleapis.com/v1beta/"
    )

    completion = client.chat.completions.create(
        model="gemini-2.5-flash-lite",
        messages=[{"role": "user", "content": query}],
        response_format={"type": "json_object"}
    )
    return completion.choices[0].message.content

def gemini_simple_call(messages):
    from openai import OpenAI
    client = OpenAI(
        api_key="AIzaSyDRYrAFPo1ddY33ONc2Zk7V9GNCFHYXs0M",
        base_url="https://generativelanguage.googleapis.com/v1beta/"
    )

    completion = client.chat.completions.create(
        model="gemini-2.5-flash-lite",
        messages=messages,
    )
    response = completion.choices[0].message.content
    save_llm_hit(messages, response)
    return response

def ollama_call(messages):
    import requests
    url = "http://localhost:11434/api/chat"

    payload = {
        "model" : "gemma3:12b",
        "messages" : messages,
        "stream" : False
    }

    response = requests.post(url=url, json=payload)

    response =  response.json()["message"]['content']
    save_llm_hit(messages, response)
    return response

def gpt_call(client, query: Union[List, str], model_name = "gpt-4o", temperature = 0):
    if isinstance(query, List):
        messages = query
    elif isinstance(query, str):
        messages = [{"role": "user", "content": query}]
    for _ in range(3):
        try:
            resp = gemini_simple_call(messages)
            return resp
        except Exception as e:
            print(f"GPT_CALL Error: {model_name}:{e}")
            time.sleep(CALL_SLEEP)
            continue
    return ""

def gpt_call_append(client, model_name, dialog_hist: List, query: str):
    dialog_hist.append({"role": "user", "content": query})
    resp = gpt_call(client, dialog_hist, model_name=model_name)
    dialog_hist.append({"role": "assistant", "content": resp})
    return resp, dialog_hist