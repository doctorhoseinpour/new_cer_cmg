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
    
    def get_current_anchor(self) -> str:
        """Build anchor path from anchor stack."""
        return '/'.join(self.anchor_stack) if self.anchor_stack else ''
    
    def classify_level(self, node: str) -> str:
        """Classify the granularity level of a node."""
        token_level = ['operator', 'literal', 'type', 'variable_name', 'call_name']
        expr_level = ['if_condition']
        stmt_level = ['return_expr', 'decl_stmt', 'expr_stmt', 'if_stmt', 'for_stmt', 'while_stmt']
        decl_level = ['parameter']
        function_level = ['function_name']
        class_level = ['class_name']

        if node in token_level:
            return 'token'
        if node in expr_level:
            return 'expr'
        if node in stmt_level:
            return 'stmt'
        if node in decl_level:
            return 'decl'
        if node in function_level:
            return 'function'
        if node in class_level:
            return 'class'
        if node == 'comment':
            return 'comment'
        if node == 'other':
            return 'expr'
        return 'expr'
    
    def get_enclosing_context(self) -> Dict[str, Optional[str]]:
        """Build enclosing context from context stack using schema naming."""
        context = {}
        
        for ctx in self.context_stack:
            ctx_type = ctx['type']
            ctx_name = ctx.get('name')
            if ctx_type == 'namespace' and ctx_name:
                context['namespace'] = ctx_name
            elif ctx_type == 'class' and ctx_name:
                context['class'] = ctx_name
            elif ctx_type == 'function' and ctx_name:
                context['function'] = ctx_name
            elif ctx_type in ['return', 'expr_stmt', 'decl_stmt', 'if_stmt',
                              'while', 'for', 'switch', 'case', 'default', 'condition']:
                context['statement'] = ctx_type
        
        return context
    
    def create_event(self, op: str, node: str, old: Optional[str] = None,
                     new: Optional[str] = None, group_id: Optional[str] = None) -> Dict[str, Any]:
        """Create a standardized event dictionary."""
        if old is None:
            old = ''
        if new is None:
            new = ''

        if op == 'insert':
            old = ''
        elif op == 'delete':
            new = ''

        event = {
            'event_id': f'e{self.event_counter}',
            'op': op,
            'node': node,
            'level': self.classify_level(node),
            'old': old,
            'new': new
        }
        
        if group_id:
            event['group_id'] = group_id
        
        context = self.get_enclosing_context()

        event['enclosing'] = context
        event['anchor'] = self.get_current_anchor()
        
        self.event_counter += 1
        return event

    def _nearest_statement_element(self) -> Optional[ET.Element]:
        statement_tags = {
            'return', 'expr_stmt', 'decl_stmt', 'if_stmt', 'for', 'while',
            'switch', 'case', 'default', 'condition'
        }
        for elem in reversed(self.element_stack[:-1]):
            if self.strip_ns(elem.tag) in statement_tags:
                return elem
        return None

    def _build_context_text(self) -> tuple:
        stmt_elem = self._nearest_statement_element()
        if stmt_elem is None:
            return None, None
        old_ctx = self.get_text_with_diff(stmt_elem, include_delete=True, include_insert=False)
        new_ctx = self.get_text_with_diff(stmt_elem, include_delete=False, include_insert=True)
        return old_ctx, new_ctx

    def _sibling_index(self, element, parent) -> int:
        if parent is None:
            return 1
        tag = self.strip_ns(element.tag)
        count = 0
        for child in list(parent):
            if self.strip_ns(child.tag) == tag:
                count += 1
                if child is element:
                    return count
        return 1

    def _index_in_container(self, element, container) -> int:
        tag = self.strip_ns(element.tag)
        count = 0
        for child in list(container):
            if self.strip_ns(child.tag) == tag:
                count += 1
                if child is element:
                    return count
        return 1

    def _build_anchor_part_with_container(self, element, parent, container, offset: int = 0) -> str:
        tag = self.strip_ns(element.tag)
        name = self.find_name_in_element(element)
        if name is None and tag in ['function', 'class', 'struct']:
            _, new_name = self.find_name_change_in_element(element)
            if new_name:
                name = new_name
        if name:
            return f'{tag}[name={name}]'
        index = self._index_in_container(element, container)
        return f'{tag}[{offset + index}]'

    def _build_anchor_part(self, element, parent) -> str:
        tag = self.strip_ns(element.tag)
        name = self.find_name_in_element(element)
        if name is None and tag in ['function', 'class', 'struct']:
            _, new_name = self.find_name_change_in_element(element)
            if new_name:
                name = new_name
        if name:
            return f'{tag}[name={name}]'
        index = self._sibling_index(element, parent)
        return f'{tag}[{index}]'

    def _nearest_statement_tag(self) -> Optional[str]:
        stmt_elem = self._nearest_statement_element()
        if stmt_elem is None:
            return None
        return self.strip_ns(stmt_elem.tag)

    def _anchor_for_nearest_tag(self, tag_name: str) -> Optional[str]:
        for idx in range(len(self.element_stack) - 1, -1, -1):
            if self.strip_ns(self.element_stack[idx].tag) == tag_name:
                return '/'.join(self.anchor_stack[:idx + 1])
        return None

    def _build_return_expr_event(self) -> Optional[Dict[str, Any]]:
        stmt_elem = self._nearest_statement_element()
        if stmt_elem is None:
            return None
        if self.strip_ns(stmt_elem.tag) != 'return':
            return None
        anchor = self._anchor_for_nearest_tag('return')
        if anchor and anchor in self.emitted_return_anchors:
            return None
        old_stmt = self.get_text_with_diff(stmt_elem, include_delete=True, include_insert=False)
        new_stmt = self.get_text_with_diff(stmt_elem, include_delete=False, include_insert=True)
        if not old_stmt or not new_stmt or old_stmt == new_stmt:
            return None
        event = self.create_event(
            op='replace',
            node='return_expr',
            old=old_stmt,
            new=new_stmt
        )
        if anchor:
            event['anchor'] = anchor
            self.emitted_return_anchors.add(anchor)
        return event

    def _map_node_type(self, tag: str, element, parent) -> str:
        if tag == 'comment':
            return 'comment'
        if tag == 'operator':
            return 'operator'
        if tag == 'literal':
            return 'literal'
        if tag == 'type':
            return 'type'
        if tag == 'parameter':
            return 'parameter'
        if tag == 'decl_stmt':
            return 'decl_stmt'
        if tag == 'expr_stmt':
            return 'expr_stmt'
        if tag == 'if_stmt':
            return 'if_stmt'
        if tag == 'for':
            return 'for_stmt'
        if tag == 'while':
            return 'while_stmt'
        if tag == 'block_content':
            return 'expr_stmt'
        if tag == 'condition':
            return 'if_condition'
        if tag == 'return':
            return 'return_expr'
        if tag == 'name':
            if self._has_ancestor_tag({'call'}):
                return 'call_name'
            return 'variable_name'
        stmt_tag = self._nearest_statement_tag()
        if stmt_tag == 'return':
            return 'return_expr'
        if stmt_tag == 'decl_stmt':
            return 'decl_stmt'
        if stmt_tag == 'expr_stmt':
            return 'expr_stmt'
        if stmt_tag == 'if_stmt':
            return 'if_stmt'
        if stmt_tag == 'for':
            return 'for_stmt'
        if stmt_tag == 'while':
            return 'while_stmt'
        return 'expr_stmt'

    def _has_ancestor_tag(self, tags: set) -> bool:
        for elem in reversed(self.element_stack[:-1]):
            if self.strip_ns(elem.tag) in tags:
                return True
        return False
    
    def extract_condition_change(self, element) -> List[Dict[str, Any]]:
        """Extract changes from a condition element as a single if_condition event."""
        events = []
        
        # Try to get the full old and new conditions
        old_text = self.get_text_with_diff(element, include_delete=True, include_insert=False)
        new_text = self.get_text_with_diff(element, include_delete=False, include_insert=True)
        
        # Strip outer parentheses if present
        if old_text and old_text.startswith('(') and old_text.endswith(')'):
            old_text = old_text[1:-1]
        if new_text and new_text.startswith('(') and new_text.endswith(')'):
            new_text = new_text[1:-1]
        
        if old_text != new_text and old_text and new_text:
            event = self.create_event(
                op='replace',
                node='if_condition',
                old=old_text,
                new=new_text
            )
            old_ctx, new_ctx = self._build_context_text()
            if old_ctx:
                event['old_context'] = old_ctx
            if new_ctx:
                event['new_context'] = new_ctx
            events.append(event)
        
        return events
    
    def extract_return_from_source(self, function_name: str) -> Optional[str]:
        """Extract the return statement for a function from the original source file."""
        if not self.old_file or not Path(self.old_file).exists():
            return None
        
        try:
            with open(self.old_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Find the function definition
            # Look for: type function_name(...) { ... return ... ; }
            # This is a simplified regex - it finds the function and looks for return statements
            pattern = rf'\b{re.escape(function_name)}\s*\([^)]*\)\s*(?:const)?\s*\{{([^}}]*?return[^;]*;)'
            match = re.search(pattern, content, re.DOTALL)
            
            if match:
                func_body = match.group(1)
                # Extract just the return statement (simple heuristic: return ... ;)
                ret_match = re.search(r'return\s+(.+?);', func_body, re.DOTALL)
                if ret_match:
                    return_expr = ret_match.group(0)  # Includes "return ... ;"
                    # Clean up whitespace
                    return self.normalize_whitespace(return_expr)
            
            return None
        except Exception as e:
            return None
    
    def decompose_block_content(self, delete_elem, insert_elem) -> List[Dict[str, Any]]:
        """Try to decompose block_content changes into smaller events."""
        events = []
        
        # Get children of delete and insert elements
        delete_children = list(delete_elem)
        insert_children = list(insert_elem)
        
        # Filter out whitespace and common elements
        delete_significant = [c for c in delete_children 
                             if self.strip_ns(c.tag) not in ['diff:ws', 'ws', 'diff:common', 'common']]
        insert_significant = [c for c in insert_children 
                             if self.strip_ns(c.tag) not in ['diff:ws', 'ws', 'diff:common', 'common']]
        
        # Special case: For convert operations with return statements, match returns with returns
        # This handles cases like: delete(return X) + insert(decl_stmt; return Y)
        delete_returns = [c for c in delete_significant if self.strip_ns(c.tag) == 'return']
        insert_returns = [c for c in insert_significant if self.strip_ns(c.tag) == 'return']
        
        if delete_returns and insert_returns:
            # Match the returns - usually same count or close
            for i, del_return in enumerate(delete_returns):
                if i < len(insert_returns):
                    ins_return = insert_returns[i]
                    
                    # Use get_text_with_diff which properly handles diff structures
                    # For delete_return (in the delete block), get old content
                    old_val = self.get_text_with_diff(del_return, include_delete=True, include_insert=False)
                    # For insert_return (in the insert block), get new content  
                    new_val = self.get_text_with_diff(ins_return, include_delete=False, include_insert=True)
                    
                    # If old_val is incomplete (just "return"), try to get it from original source file
                    if old_val and old_val.strip() == 'return':
                        # Find the function name from context
                        func_name = None
                        for ctx in reversed(self.context_stack):
                            if ctx['type'] == 'function':
                                func_name = ctx.get('name') or ctx.get('old_name')
                                break
                        
                        if func_name:
                            source_return = self.extract_return_from_source(func_name)
                            if source_return:
                                old_val = source_return
                    
                    if old_val or new_val:
                        # Clean up whitespace
                        old_val = self.normalize_whitespace(old_val) if old_val else old_val
                        new_val = self.normalize_whitespace(new_val) if new_val else new_val
                        
                        events.append(self.create_event(
                            op='replace',
                            node='return_expr',
                            old=old_val,
                            new=new_val
                        ))
                    # Remove from significant lists so we don't process them again
                    delete_significant.remove(del_return)
                    insert_significant.remove(ins_return)
        
        # If we have structure inside, try to decompose
        if delete_significant or insert_significant:
            # Handle pure deletes
            for del_child in delete_significant:
                del_tag = self.strip_ns(del_child.tag)
                if del_tag not in ['diff:ws', 'ws', 'diff:common', 'common']:
                    # Check if there's a corresponding insert
                    found_match = False
                    for ins_child in insert_significant:
                        ins_tag = self.strip_ns(ins_child.tag)
                        if ins_tag == del_tag:
                            # It's a replacement
                            old_val = self.get_text_content(del_child, skip_diff=True)
                            new_val = self.get_text_content(ins_child, skip_diff=True)
                            if old_val != new_val:
                                event = self.create_event(
                                    op='replace',
                                    node=self._map_node_type(del_tag, del_child, None),
                                    old=old_val,
                                    new=new_val
                                )
                                if event['node'] in ['if_stmt', 'for_stmt', 'while_stmt']:
                                    event['old_context'] = old_val
                                    event['new_context'] = new_val
                                events.append(event)
                            found_match = True
                            insert_significant.remove(ins_child)
                            break
                    
                    if not found_match:
                        # Pure delete
                        old_val = self.get_text_content(del_child, skip_diff=True)
                        if old_val:
                            events.append(self.create_event(
                                op='delete',
                                node=self._map_node_type(del_tag, del_child, None),
                                old=old_val
                            ))
            
            # Remaining inserts are pure additions
            for ins_child in insert_significant:
                ins_tag = self.strip_ns(ins_child.tag)
                if ins_tag not in ['diff:ws', 'ws', 'diff:common', 'common']:
                    new_val = self.get_text_content(ins_child, skip_diff=True)
                    if new_val:
                        events.append(self.create_event(
                            op='insert',
                            node=self._map_node_type(ins_tag, ins_child, None),
                            new=new_val
                        ))
        
        # If no decomposition possible, fall back to coarse block_content
        if not events:
            old_val = self.get_text_content(delete_elem)
            new_val = self.get_text_content(insert_elem)
            if old_val or new_val:
                events.append(self.create_event(
                    op='replace',
                    node='block',
                    old=old_val,
                    new=new_val
                ))
        
        return events
    
    def extract_change_info(self, parent, delete_elem, insert_elem) -> List[Dict[str, Any]]:
        """Extract change information from diff:delete and diff:insert pair."""
        events = []
        op_type = delete_elem.get('type', 'replace')
        
        # Get the node type from parent element
        parent_tag = self.strip_ns(parent.tag)
        
        # Special handling for conditions - create single if_condition event
        if parent_tag == 'condition':
            return self.extract_condition_change(parent)
        
        # Special handling for return statements - get full old/new statements
        if parent_tag == 'return':
            # Get the complete return statement from both versions
            old_stmt = self.get_text_with_diff(parent, include_delete=True, include_insert=False)
            new_stmt = self.get_text_with_diff(parent, include_delete=False, include_insert=True)
            
            if old_stmt != new_stmt and old_stmt and new_stmt:
                events.append(self.create_event(
                    op='replace',
                    node='return_expr',
                    old=old_stmt,
                    new=new_stmt
                ))
                return events

        if parent_tag == 'comment':
            old_comment = self.get_text_with_diff(parent, include_delete=True, include_insert=False, normalize=False)
            new_comment = self.get_text_with_diff(parent, include_delete=False, include_insert=True, normalize=False)
            if old_comment or new_comment:
                op = 'replace' if old_comment and new_comment and old_comment != new_comment else (
                    'delete' if old_comment and not new_comment else 'insert'
                )
                events.append(self.create_event(
                    op=op,
                    node='comment',
                    old=old_comment,
                    new=new_comment
                ))
                return events
        
        # Special handling for block_content - try to decompose
        if parent_tag == 'block_content' or op_type == 'convert':
            decomposed = self.decompose_block_content(delete_elem, insert_elem)
            if decomposed:
                return decomposed
        
        # Refine node type for better granularity
        node_type = self._map_node_type(parent_tag, parent, None)

        return_event = None
        if self._nearest_statement_tag() == 'return':
            return_event = self._build_return_expr_event()
        
        # Get old and new values
        old_value = self.get_text_content(delete_elem)
        new_value = self.get_text_content(insert_elem)
        
        if not old_value and not new_value:
            return []
        
        if return_event is not None:
            events.append(return_event)
            return events

        event = self.create_event(
            op='replace',
            node=node_type,
            old=old_value,
            new=new_value
        )

        if event['level'] == 'token':
            old_ctx, new_ctx = self._build_context_text()
            if old_ctx:
                event['old_context'] = old_ctx
            if new_ctx:
                event['new_context'] = new_ctx
        elif event['node'] in ['if_stmt', 'for_stmt', 'while_stmt']:
            event['old_context'] = old_value
            event['new_context'] = new_value
        
        events.append(event)
        return events
    
    def extract_insert_info(self, parent, insert_elem) -> List[Dict[str, Any]]:
        """Extract insert information from standalone diff:insert."""
        events = []
        
        # Check if insert contains specific structures
        insert_children = list(insert_elem)
        
        # Filter out diff:ws (whitespace) children
        significant_children = [c for c in insert_children 
                                if self.strip_ns(c.tag) not in ['diff:ws', 'ws']]
        
        if significant_children:
            # For each significant child, create a separate insert event
            for child in significant_children:
                child_tag = self.strip_ns(child.tag)
                
                # Skip whitespace and common elements
                if child_tag in ['diff:ws', 'ws', 'diff:common', 'common']:
                    continue
                
                # Determine node type and extract content
                if child_tag in ['function', 'struct', 'class', 'decl_stmt',
                                 'expr_stmt', 'parameter', 'if_stmt', 'return',
                                 'for', 'while', 'switch', 'comment']:
                    if self._nearest_statement_tag() == 'return':
                        return_event = self._build_return_expr_event()
                        if return_event is not None:
                            events.append(return_event)
                            continue
                    if child_tag == 'function':
                        node_type = 'function_name'
                        new_value = self.find_name_in_element(child) or ''
                    elif child_tag in ['class', 'struct']:
                        node_type = 'class_name'
                        new_value = self.find_name_in_element(child) or ''
                    else:
                        node_type = self._map_node_type(child_tag, child, parent)
                        if child_tag == 'comment':
                            new_value = self.get_text_content(child, normalize=False, skip_diff=True)
                        else:
                            new_value = self.get_text_content(child, skip_diff=True)
                    
                    if new_value:
                        event = self.create_event(
                            op='insert',
                            node=node_type,
                            new=new_value
                        )
                        existing_count = sum(
                            1 for c in list(parent)
                            if self.strip_ns(c.tag) == child_tag
                        )
                        anchor_part = self._build_anchor_part_with_container(
                            child,
                            parent,
                            insert_elem,
                            offset=existing_count
                        )
                        event['anchor'] = '/'.join(self.anchor_stack + [anchor_part])
                        events.append(event)
        
        # If no significant children found, treat the whole insert as one event
        if not events:
            parent_tag = self.strip_ns(parent.tag)
            node_type = self._map_node_type(parent_tag, parent, None)
            if parent_tag == 'comment':
                new_value = self.get_text_content(insert_elem, normalize=False)
            else:
                new_value = self.get_text_content(insert_elem)
            
            if new_value:
                if self._nearest_statement_tag() == 'return':
                    return_event = self._build_return_expr_event()
                    if return_event is not None:
                        events.append(return_event)
                        return events
                event = self.create_event(
                    op='insert',
                    node=node_type,
                    new=new_value
                )
                event['anchor'] = self.get_current_anchor()
                if self._nearest_statement_tag() == 'return':
                    return_event = self._build_return_expr_event()
                    if return_event is not None:
                        events.append(return_event)
                        return events
                if event['level'] == 'token':
                    old_ctx, new_ctx = self._build_context_text()
                    if old_ctx:
                        event['old_context'] = old_ctx
                    if new_ctx:
                        event['new_context'] = new_ctx
                events.append(event)
        
        return events
    
    def extract_delete_info(self, parent, delete_elem) -> List[Dict[str, Any]]:
        """Extract delete information from standalone diff:delete."""
        events = []
        parent_tag = self.strip_ns(parent.tag)
        
        # Check if delete contains a specific structure
        delete_children = list(delete_elem)
        anchor_target = None
        if delete_children:
            for child in delete_children:
                child_tag = self.strip_ns(child.tag)
                if child_tag in ['function', 'struct', 'class', 'decl_stmt',
                                 'expr_stmt', 'parameter', 'if_stmt', 'return',
                                 'comment']:
                    if child_tag == 'function':
                        node_type = 'function_name'
                        old_value = self.find_name_in_element(child) or ''
                    elif child_tag in ['class', 'struct']:
                        node_type = 'class_name'
                        old_value = self.find_name_in_element(child) or ''
                    else:
                        node_type = self._map_node_type(child_tag, child, parent)
                        if child_tag == 'comment':
                            old_value = self.get_text_content(child, normalize=False, skip_diff=True)
                        else:
                            old_value = self.get_text_content(child, skip_diff=True)
                    anchor_target = child
                    break
            else:
                node_type = self._map_node_type(parent_tag, parent, None)
                if parent_tag == 'comment':
                    old_value = self.get_text_content(delete_elem, normalize=False)
                else:
                    old_value = self.get_text_content(delete_elem)
                anchor_target = parent
        else:
            node_type = self._map_node_type(parent_tag, parent, None)
            if parent_tag == 'comment':
                old_value = self.get_text_content(delete_elem, normalize=False)
            else:
                old_value = self.get_text_content(delete_elem)
            anchor_target = parent
        
        if not old_value:
            return []

        if self._nearest_statement_tag() == 'return':
            return_event = self._build_return_expr_event()
            if return_event is not None:
                events.append(return_event)
                return events
        
        event = self.create_event(
            op='delete',
            node=node_type,
            old=old_value
        )
        if anchor_target is parent:
            event['anchor'] = self.get_current_anchor()
        elif anchor_target is not None:
            existing_count = sum(
                1 for c in list(parent)
                if self.strip_ns(c.tag) == self.strip_ns(anchor_target.tag)
            )
            anchor_part = self._build_anchor_part_with_container(
                anchor_target,
                parent,
                delete_elem,
                offset=existing_count
            )
            event['anchor'] = '/'.join(self.anchor_stack + [anchor_part])

        if event['level'] == 'token':
            old_ctx, new_ctx = self._build_context_text()
            if old_ctx:
                event['old_context'] = old_ctx
            if new_ctx:
                event['new_context'] = new_ctx
        
        events.append(event)
        return events
    
    def find_name_in_element(self, element) -> Optional[str]:
        """Find the name child element in the given element."""
        # Look for direct <name> child
        for child in element:
            tag = self.strip_ns(child.tag)
            if tag == 'name':
                # Check if this name contains diff:delete/insert (renamed)
                name_children = list(child)
                has_diff = any(self.strip_ns(c.tag) in ['delete', 'insert', 'diff:delete', 'diff:insert'] 
                              for c in name_children)
                if has_diff:
                    return None  # Will be handled separately
                
                # Get the text content, handling nested names
                text = self.get_text_content(child, skip_diff=True)
                # For nested names like std::cout, return the last part
                if '::' in text:
                    parts = [p.strip() for p in text.split('::')]
                    return parts[-1] if parts else text
                return text
        return None
    
    def find_name_change_in_element(self, element) -> tuple:
        """Find old and new names if the element's name was renamed."""
        # Look for direct <name> child containing diff elements
        for child in element:
            tag = self.strip_ns(child.tag)
            if tag == 'name':
                name_children = list(child)
                delete_elem = None
                insert_elem = None
                
                for nc in name_children:
                    nc_tag = self.strip_ns(nc.tag)
                    # Match both 'delete' (after stripping namespace) and 'diff:delete'
                    if nc_tag == 'delete' or 'delete' in nc_tag.lower():
                        delete_elem = nc
                    elif nc_tag == 'insert' or 'insert' in nc_tag.lower():
                        insert_elem = nc
                
                if delete_elem is not None and insert_elem is not None:
                    old_name = self.get_text_content(delete_elem)
                    new_name = self.get_text_content(insert_elem)
                    if old_name and new_name:
                        return old_name, new_name
        
        return None, None
    
    def _has_diff_changes(self, element) -> bool:
        """Check if element has any diff changes in it or its descendants."""
        def has_diff(elem):
            tag = self.strip_ns(elem.tag)
            if tag in ['delete', 'diff:delete', 'insert', 'diff:insert']:
                return True
            for child in elem:
                if has_diff(child):
                    return True
            return False
        return has_diff(element)
    
    def process_element(self, element, parent=None):
        """Recursively process XML element to extract changes."""
        tag = self.strip_ns(element.tag)
        
        # Special handling for condition elements - extract as single if_condition event
        if tag == 'condition' and self._has_diff_changes(element):
            extracted = self.extract_condition_change(element)
            self.events.extend(extracted)
            return  # Don't recurse into children - already handled
        
        self.element_stack.append(element)

        # Build anchor
        anchor_part = tag
        anchor_part = self._build_anchor_part(element, parent)
        
        self.anchor_stack.append(anchor_part)
        
        # Track context for class, function, and statement types
        context_info = None
        emitted_rename = False
        
        if tag == 'class':
            old_name, new_name = self.find_name_change_in_element(element)
            if old_name and new_name:
                context_info = {'type': 'class', 'name': new_name}
                # Emit a rename event with group_id
                group_id = f'g{self.group_counter}'
                self.group_counter += 1
                self.rename_groups[f'class:{old_name}:{new_name}'] = group_id

                event = self.create_event(
                    op='replace',
                    node='class_name',
                    old=old_name,
                    new=new_name,
                    group_id=group_id
                )
                self.events.append(event)
                emitted_rename = True
            else:
                name = self.find_name_in_element(element)
                context_info = {'type': 'class', 'name': name}
                
        elif tag == 'function':
            old_name, new_name = self.find_name_change_in_element(element)
            if old_name and new_name:
                context_info = {'type': 'function', 'name': new_name}
                # Emit a rename event with group_id - only emit once
                rename_key = f'function:{old_name}:{new_name}'
                if rename_key not in self.rename_groups:
                    group_id = f'g{self.group_counter}'
                    self.group_counter += 1
                    self.rename_groups[rename_key] = group_id

                    event = self.create_event(
                        op='replace',
                        node='function_name',
                        old=old_name,
                        new=new_name,
                        group_id=group_id
                    )
                    self.events.append(event)
                    emitted_rename = True
            else:
                name = self.find_name_in_element(element)
                context_info = {'type': 'function', 'name': name}
                
        elif tag in ['return', 'expr_stmt', 'decl_stmt', 'if_stmt', 'while', 'for', 
                     'switch', 'case', 'default', 'block_content', 'condition']:
            context_info = {'type': tag, 'name': None}
        elif tag == 'struct':
            name = self.find_name_in_element(element)
            context_info = {'type': 'struct', 'name': name}
        
        # Push context if we found one
        if context_info:
            self.context_stack.append(context_info)
        
        # Check for diff elements in children
        children = list(element)
        i = 0
        while i < len(children):
            child = children[i]
            child_tag = self.strip_ns(child.tag)
            
            # Skip if this is the name element and we already emitted a rename for this function/class
            if child_tag == 'name' and emitted_rename:
                i += 1
                continue
            
            # Look for diff:delete followed by diff:insert (replace operation)
            if child_tag in ['delete', 'diff:delete']:
                # Check if next sibling is diff:insert
                if i + 1 < len(children):
                    next_child = children[i + 1]
                    next_tag = self.strip_ns(next_child.tag)
                    if next_tag in ['insert', 'diff:insert']:
                        # Found a delete/insert pair - this is a replace
                        extracted = self.extract_change_info(element, child, next_child)
                        
                        # Check if this is a name change in a call (part of function rename group)
                        if tag == 'name' and parent is not None:
                            parent_tag = self.strip_ns(parent.tag)
                            if parent_tag == 'call':
                                # This is a call site rename - add to existing group
                                for event in extracted:
                                    if event['node'] == 'call_name':
                                        rename_key = f"function:{event['old']}:{event['new']}"
                                        if rename_key in self.rename_groups:
                                            event['group_id'] = self.rename_groups[rename_key]
                        
                        self.events.extend(extracted)
                        i += 2  # Skip both elements
                        continue
                
                # Standalone delete
                extracted = self.extract_delete_info(element, child)
                self.events.extend(extracted)
                i += 1
                continue
                
            elif child_tag in ['insert', 'diff:insert']:
                # Standalone insert
                # Check if it's part of a replace (previous was delete) - already handled above
                if i > 0:
                    prev_child = children[i - 1]
                    prev_tag = self.strip_ns(prev_child.tag)
                    if prev_tag in ['delete', 'diff:delete']:
                        # Already handled in the delete case above
                        i += 1
                        continue
                
                # True standalone insert - may return multiple events
                extracted = self.extract_insert_info(element, child)
                self.events.extend(extracted)
                i += 1
                continue
            
            # Recursively process child
            self.process_element(child, element)
            i += 1
        
        # Pop context
        if context_info:
            self.context_stack.pop()
        
        # Pop anchor
        self.anchor_stack.pop()
        self.element_stack.pop()
    
    def extract_file_info(self, root) -> tuple:
        """Extract old and new filenames from XML root."""
        # Find the inner unit element with filename attribute
        for unit in root.findall('.//src:unit[@filename]', self.NAMESPACES):
            filename = unit.get('filename', '')
            if '|' in filename:
                old_file, new_file = filename.split('|', 1)
                # Normalize path separators for anchors
                return old_file.strip(), new_file.strip()
        return None, None

    def extract_changes(self, xml_file: str,
                        path_old_override: Optional[str] = None,
                        path_new_override: Optional[str] = None) -> Dict[str, Any]:
        """Extract changes from XML file."""
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # Extract file information
        old_file, new_file = self.extract_file_info(root)

        path_old = path_old_override or old_file or ''
        path_new = path_new_override or new_file or ''
        if not path_old and path_new:
            path_old = path_new
        if not path_new and path_old:
            path_new = path_old

        # Set file paths for source fallback
        if path_old:
            self.old_file = path_old
        
        # Process all elements to find changes
        self.process_element(root)

        result = {
            'file': {
                'path_old': path_old,
                'path_new': path_new
            },
            'events': self.events
        }
        
        return result


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Convert srcDiff XML output to CER (Change Event Representation) format."
    )
    parser.add_argument("input_xml", help="Path to srcDiff XML file")
    parser.add_argument("output_json", nargs="?", help="Path to output JSON file")
    parser.add_argument("--repo", dest="repo", default="", help="Optional repository name")
    parser.add_argument("--commit-old", dest="commit_old", default="", help="Optional old commit")
    parser.add_argument("--commit-new", dest="commit_new", default="", help="Optional new commit")
    parser.add_argument("--path-old", dest="path_old", default="", help="Override old file path")
    parser.add_argument("--path-new", dest="path_new", default="", help="Override new file path")
    return parser.parse_args()


def main():
    """Main function to convert XML diff to CER (Change Event Representation)."""
    args = _parse_args()

    input_file = Path(args.input_xml)

    if not input_file.exists():
        print(f"Error: Input file '{input_file}' not found", file=sys.stderr)
        sys.exit(1)

    # Determine output file
    if args.output_json:
        output_file = Path(args.output_json)
    else:
        # Use _CER.json suffix for Change Event Representation
        output_file = input_file.with_name(input_file.stem.replace('_diff', '') + '_CER.json')
    
    try:
        # Extract changes
        extractor = ChangeExtractor()
        result = extractor.extract_changes(
            str(input_file),
            path_old_override=args.path_old or None,
            path_new_override=args.path_new or None
        )

        if args.repo:
            result['repo'] = args.repo
        if args.commit_old:
            result['commit_old'] = args.commit_old
        if args.commit_new:
            result['commit_new'] = args.commit_new
        
        # Write JSON output
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"Successfully converted '{input_file}' to '{output_file}'")
        print(f"Extracted {len(result['events'])} change event(s)")
        
    except ET.ParseError as e:
        print(f"Error parsing XML: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
