#!/usr/bin/env python3
"""Extract semantic changes from srcDiff XML output to CER (Changed Event Representation) format."""

import argparse
import json
import xml.etree.ElementTree as ET
import sys
import re
from pathlib import Path
from typing import List, Dict, Optional, Any


class ChangeExtractor:
    """Extract changes from srcDiff XML with enclosing context."""
    
    # Define namespace mappings
    NAMESPACES = {
        'src': 'http://www.srcML.org/srcML/src',
        'diff': 'http://www.srcDiff',
        'cpp': 'http://www.srcML.org/srcML/cpp'
    }
    
    def __init__(self):
        self.events = []
        self.context_stack = []
        self.anchor_stack = []
        self.element_stack = []
        self.event_counter = 1
        self.group_counter = 1
        self.rename_groups = {}  # Track renames to avoid duplicates
        self.emitted_return_anchors = set()
        self.old_file = ''  # Path to original file for fallback extraction
        
    def strip_ns(self, tag: str) -> str:
        """Remove namespace from tag."""
        if '}' in tag:
            return tag.split('}', 1)[1]
        return tag
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in code snippets for readability."""
        # Replace multiple spaces/tabs/newlines with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Add space after commas if missing  
        text = re.sub(r',(?!\s)', ', ', text)
        
        # Add space after keywords
        for kw in ['if', 'for', 'while', 'return', 'switch', 'struct', 'class', 'const']:
            text = re.sub(rf'\b{kw}(?!\s)', f'{kw} ', text)
        
        # Add space after type names before identifiers (common C++ pattern)
        # Match: double/int/float/etc followed immediately by lowercase letter
        text = re.sub(r'\b(double|int|float|char|bool|void|long|short|unsigned|signed)([a-z_])', r'\1 \2', text)
        
        # Fix spacing around & and * in types: Type&name -> Type& name, Type*name -> Type* name
        text = re.sub(r'([&*])([a-zA-Z_])', r'\1 \2', text)
        
        # Add space after semicolons if missing
        text = re.sub(r';(?!\s|$)', '; ', text)
        
        # Add space around braces in inline definitions
        text = re.sub(r'([a-zA-Z_])\{', r'\1 {', text)
        text = re.sub(r'\}([a-zA-Z_;])', r'} \1', text)
        
        # Clean up any multiple spaces again
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
    
    def get_text_content(self, element, normalize=True, skip_diff=False) -> str:
        """Get all text content from element and its children.
        
        Args:
            element: XML element to extract text from
            normalize: Whether to normalize whitespace
            skip_diff: If True, skip diff:delete/insert elements (for clean code)
        """
        text_parts = []
        
        def traverse(elem):
            tag = self.strip_ns(elem.tag)
            # Skip diff structural elements but preserve whitespace content
            if skip_diff:
                if tag in ['diff:delete', 'delete', 'diff:insert', 'insert']:
                    # Skip these entirely
                    return
                elif tag in ['diff:ws', 'ws', 'diff:common', 'common']:
                    # Preserve text content of whitespace elements
                    if elem.text:
                        text_parts.append(elem.text)
                    for child in elem:
                        traverse(child)
                        if child.tail:
                            text_parts.append(child.tail)
                    return
            
            if elem.text:
                text_parts.append(elem.text)
            for child in elem:
                traverse(child)
                if child.tail:
                    text_parts.append(child.tail)
        
        traverse(element)
        result = ''.join(text_parts).strip()
        
        if normalize:
            result = self.normalize_whitespace(result)
        
        return result
    
    def get_text_with_diff(self, element, include_delete=True, include_insert=True, normalize=True) -> str:
        """Get text content including diff elements based on flags."""
        text_parts = []
        
        def traverse(elem):
            tag = self.strip_ns(elem.tag)
            
            # Handle diff elements
            if tag in ['diff:delete', 'delete']:
                if include_delete:
                    if elem.text:
                        text_parts.append(elem.text)
                    for child in elem:
                        traverse(child)
                        if child.tail:
                            text_parts.append(child.tail)
                return
            elif tag in ['diff:insert', 'insert']:
                if include_insert:
                    if elem.text:
                        text_parts.append(elem.text)
                    for child in elem:
                        traverse(child)
                        if child.tail:
                            text_parts.append(child.tail)
                return
            elif tag in ['diff:ws', 'ws', 'diff:common', 'common']:
                if elem.text:
                    text_parts.append(elem.text)
                for child in elem:
                    traverse(child)
                    if child.tail:
                        text_parts.append(child.tail)
                return
            
            if elem.text:
                text_parts.append(elem.text)
            for child in elem:
                traverse(child)
                if child.tail:
                    text_parts.append(child.tail)
        
        traverse(element)
        result = ''.join(text_parts).strip()
        if normalize:
            return self.normalize_whitespace(result)
        return result

# (truncated for brevity in replication copy) -- full extractor implementation is included in original repo
