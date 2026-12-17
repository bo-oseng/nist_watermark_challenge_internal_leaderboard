import os
import re
import sys
import json
import yaml
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET 
from dataclasses import dataclass, field

def parse_xml_mappings(xml_path):
    """
    Parses submission.xml to map image filenames to string topic IDs and metadata.
    Fully backward-compatible with quality_eval.py and other evaluation tools.
    """
    if not os.path.exists(xml_path):
        return {}, {}

    tree = ET.parse(xml_path)
    root = tree.getroot()

    file_to_topic = {}
    topic_metadata = {}

    for topic_node in root.findall(".//EmbedderTopicResult"):
        topic_id = topic_node.get("topic")
        eval_div = topic_node.get("eval_diversity", "F").upper() in ("T", "TRUE", "1")
        prompt = topic_node.get("prompt", "")

        topic_metadata[topic_id] = {
            "eval_diversity": eval_div,
            "prompt": prompt
        }

        for img_node in topic_node.findall("Image"):
            wm_file = img_node.get("filename")
            clean_file = img_node.get("filename_unwatermarked")
            
            if wm_file:
                file_to_topic[wm_file] = topic_id
            if clean_file:
                file_to_topic[clean_file] = topic_id

    return file_to_topic, topic_metadata

def get_run_data(xml_path, tasks):
    """
    Returns a dictionary with data from the XML submission
    """
    tree = ET.parse(xml_path)
    root = tree.getroot() 

    num_tasks = len(tasks)
    team_name = root.get("teamName", "unknown_team").strip()

    embedder_run_result = root.find("EmbedderRunResult")
    embedder_topic_result = embedder_run_result.find("EmbedderTopicResult")

    # Gets attributes of run for the dictionary
    training_data = embedder_run_result.get("trainingData", "unknown").strip()
    priority = embedder_run_result.get("priority", "unknown").strip()
    trained = embedder_run_result.get("trained").strip().lower()
    trained_bool = True if trained in ["t", "true"] else False
    desc = embedder_run_result.get("desc", "unknown").strip()
    link = embedder_run_result.get("link", "unknown").strip()
    model = embedder_run_result.get("model", "unknown").strip()
    approach = embedder_topic_result.get("approach")

    return {
        "team_name": team_name,
        "approach": approach,
        "num_topics": num_tasks,
        "priority": priority,
        "training_data": training_data,
        "trained": trained_bool,
        "model": model,
        "link": link,
        "description": desc,
    }