import os
import re
import sys
import json
import yaml
import argparse
from typing import List, Tuple
import xml.etree.ElementTree as ET 
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if os.path.join(ROOT_DIR, "configs") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "configs"))
if os.path.join(ROOT_DIR, "datasets") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "datasets"))

from xml_parser import parseinput_xml
from xml_utils import get_run_data

CONFIG_PATH = os.path.join(ROOT_DIR, "configs", "pipeline_config.yaml")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

SUBMISSION_XML_PATH = config["file_paths"]["submission_xml"]

def get_args():
    parser = argparse.ArgumentParser(description="Submission Validator")
    parser.add_argument("--topics", type=str, required=True, help="XML file of topics")
    parser.add_argument(
        "--format_only",
        action="store_true",
        help=(
        "Only validate the XML formatting. "
        "If omitted, also validate that all topics are included in the submission."
        )
    )
    return parser.parse_args()

def validate_topics(xml_path, tasks):
    """
    Make sure that every topic in Topic XML file is included in submission
    """
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"Topic XML file path not found at: {xml_path}")

    # Get list of submission topics
    submission_topics = [task.topic_id for task in tasks]
    
    tree = ET.parse(xml_path)
    root = tree.getroot()

    xml_topics = []

    for topic in root.findall("topic"):
        xml_topics.append(topic.findtext("num"))

    # Make sure that the set of submission topics and set of required topics is the same
    if set(xml_topics) != set(submission_topics):
        raise ValueError(f"Submission incomplete: not all topics present in submission XML file")

if __name__ == "__main__":
    args = get_args()
    topic_xml = args.topics
    format_only = args.format_only
    
    team_name, tasks = parseinput_xml(SUBMISSION_XML_PATH)

    if not format_only:
        validate_topics(topic_xml, tasks)
        
    print("XML and Image Validation Passed\n")

    data = get_run_data(SUBMISSION_XML_PATH, tasks)
    print(f"Team Name: {team_name}")
    print(f"# Topics: {data["num_topics"]}")
    print(f"Approach: {data["approach"]}")
    print(f"Priority: {data["priority"]}")