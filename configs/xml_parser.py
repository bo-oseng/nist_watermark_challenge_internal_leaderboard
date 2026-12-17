import os
import re
import sys
import json
import yaml
from pathlib import Path
from typing import List, Tuple
from collections import Counter
import xml.etree.ElementTree as ET 
from dataclasses import dataclass, field

@dataclass
class EvaluationTask:
    topic_id: str        
    num_images: int
    eval_diversity: bool
    prompt: str
    prompt_id: int
    prompt_usage: str        # Captures usage="text-based-generation / image-based-generation"
    image_reference: str     # Captures the watermarked reference filename (e.g., img_1562.png)
    watermark_paradigm: str  # Captures watermark type ((e.g., "post-hoc", "latent)"
    payload_bits: str        # The raw bit string payload
    payload_type: str        # Captures type="multi-bit" or "zero-bit"
    payload_length: int      # Captures length="32"
    resolution: Tuple[int, int]

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if os.path.join(ROOT_DIR, "configs") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "configs"))
if os.path.join(ROOT_DIR, "datasets") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "datasets"))

CONFIG_PATH = os.path.join(ROOT_DIR, "configs", "pipeline_config.yaml")

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

SUBMISSION_XML_PATH = config["file_paths"]["submission_xml"]

def parseinput_xml(xml_path: str) -> List[EvaluationTask]:
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML file not found at: {xml_path}")
    
    embedder_run_result_keys = config["evaluation"]["embedder_run_result_keys"]
    embedder_topic_result_keys = config["evaluation"]["embedder_topic_result_keys"]
    image_keys = config["evaluation"]["image_keys"]
    unwatermarked_path = config["file_paths"]["clean_images"]
    watermarked_path = config["file_paths"]["output_dir"]

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Make sure team name is defined
    team_name = root.get("teamName", "unknown_team").strip()
    if team_name == "unknown_team":
        raise ValueError("Team Name not defined")
    
    # Make sure correct keys are in EmbedderRunresult
    embedder_run_result = root.find("EmbedderRunResult")
    err_attrs = list(embedder_run_result.attrib.keys())
    if set(err_attrs) != set(embedder_run_result_keys):
        raise ValueError(f"EmbedderRunResult parameters don't match. Required parameters: {embedder_run_result_keys}")
    
    evaluation_suite: List[EvaluationTask] = []

    # Loop through all topics in XML
    for topic_node in root.findall(".//EmbedderTopicResult"):
        # Make sure correct keys are in EmbedderTopicResults
        attrs = list(topic_node.attrib.keys())
        vals = list(topic_node.attrib.values())        
        topic_id = topic_node.get("topic", "topic_empty").strip()
        if set(attrs) != set(embedder_topic_result_keys):
            raise ValueError(f"EmbedderTopicResult parameters don't match for {topic_id}. Required parameters: {embedder_topic_result_keys}")

        raw_eval_diversity = topic_node.get("eval_diversity", "eval_diversity_empty")
        eval_diversity = True if raw_eval_diversity.upper() in ["T", "TRUE"] else False
        approach = topic_node.get("approach", "approach_empty")

        if approach not in ["post-hoc", "image-based-generation", "text-based-generation"]:
            raise ValueError(f"Given approach is {approach}. approach must be in [\"post-hoc\", \"image-based-generation\", \"text-based-generation\"]")

        # Find number of images
        image_nodes = topic_node.findall("Image")
        num_images = len(image_nodes)
        if num_images < 1:
            raise ValueError(f"No images specified in {topic_id}: Must have at least 1 image")
        
        # Get watermark approach
        if "post-hoc" in approach.lower() or num_images == 1:
            watermark_paradigm = "post-hoc"
        else:
            watermark_paradigm = "latent"
        
        image_refs = []

        # Extract prompt ID from topic ID
        match = re.search(r'\d+', topic_id)
        if match: 
            prompt_id = int(match.group())
        else:
            raise ValueError(f"No digits found in topic ID")

        # ELSE: Default to missing strings if value error occurs
        prompt_usage = approach

        prompt_text = topic_node.get("prompt", "").strip()

        if approach == "text-based-generation" and prompt_text == "":
            raise ValueError(f"Approach and prompt text don't match in {topic_id}")

        if approach in ["image-based-generation", "post-hoc"] and prompt_text != "":
            raise ValueError(f"Approach and prompt text don't match in {topic_id}")


        # Loop over each image in the topic
        for image in image_nodes:
            if image.attrib.keys() != set(image_keys):
                raise ValueError(f"Image parameters don't match for {topic_id}. Required parameters: {image_keys}")
            
            # Make sure specified images exist
            watermarked_image = Path(watermarked_path) / image.get("filename")
            if not watermarked_image.exists():
                raise FileNotFoundError(f"File {watermarked_image} does not exist")
            unwatermarked_image = Path(unwatermarked_path) / image.get("filename_unwatermarked")
            if not unwatermarked_image.exists():
                raise FileNotFoundError(f"File {unwatermarked_image} does not exist")

            payload_bits = image.get("payloadValue")
            try:
                payload_length = int(image.get("payloadLength"))
            except (ValueError, TypeError) as e:
                print(f"{topic_id}: Specified payload length is not an int: {e}")
                raise SystemExit(1)
            payload_type = image.get("payloadType")

            # Make sure payloads and payload types match up, as well as validating payload lengths
            if payload_length not in config["evaluation"]["payload_lengths"] and payload_length != 0:
                raise ValueError(f"Listed length of payload (\"{payload_length}\") not in allowed payload lengths. Available lengths: {config["evaluation"]["payload_lengths"]} or 0 for \"zero-bit\"")
            if (payload_bits != "0" and payload_type == "zero-bit") or (len(payload_bits) == 0 and payload_type == "multi-bit"):
                raise ValueError(f"Given payload (\"{payload_bits}\") does not conform to given payload type (\"{payload_type}\") in {topic_id}")
            if payload_length != len(payload_bits):
                if payload_bits == "0" and payload_length == 0:
                    pass
                else: 
                    print(payload_bits)
                    print(payload_length)
                    raise ValueError(f"Listed length of payload (\"{payload_length}\") different than length of given payload: \"{payload_bits}\" (length {len(payload_bits)}) in {topic_id}")
            
            # Add image ref to list
            image_refs.append((str(watermarked_image), str(unwatermarked_image)))

        # Extract the payload
        first_image = image_nodes[0]
        image_ref = list(set(image_refs))

        payload_bits = first_image.get("payloadValue", "")
        payload_type = first_image.get("payloadType", "zero-bit")
        payload_length = int(first_image.get("payloadLength", "0"))

        resolution = (1024, 1024) # Default resolution

        # Assemble individual task item
        task = EvaluationTask(
            topic_id=topic_id,
            num_images=num_images,
            eval_diversity=eval_diversity,
            prompt=prompt_text,
            prompt_id=prompt_id,
            prompt_usage=prompt_usage,
            image_reference=image_ref,
            watermark_paradigm=watermark_paradigm,
            payload_bits=payload_bits,
            payload_type=payload_type,
            payload_length=payload_length,
            resolution=resolution
        )
        
        # Append to tracker
        evaluation_suite.append(task)

    return team_name, evaluation_suite


if __name__ == "__main__":
    team_name, tasks = parseinput_xml(SUBMISSION_XML_PATH)
    print("\n")
    for task in tasks:
        print(f"topic_id: {task.topic_id}")
        print(f"num_images: {task.num_images}")
        print(f"eval_diversity: {task.eval_diversity}")
        print(f"prompt: {task.prompt}")
        print(f"prompt_id: {task.prompt_id}")
        print(f"prompt_usage: {task.prompt_usage}")
        print(f"image_reference: {task.image_reference}")
        print(f"watermark_paradigm: {task.watermark_paradigm}")
        print(f"payload_bits: {task.payload_bits}")
        print(f"payload_type: {task.payload_type}")
        print(f"payload_length: {task.payload_length}")
        print(f"resolution: {task.resolution}")
        print("-" * 40)