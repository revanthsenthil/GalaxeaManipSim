"""Seeing what a model holds in its hidden vectors while a robot works. See xmem/LATENTS.md.

record (lab environment)  a finished episode -> pictures, robot state and facts, every few steps
encode (torch)            pictures -> vectors: ResNet-18, or any other model added there
memory (torch)            vectors -> hidden states of memory layers, trained to answer questions about the past
view (torch or lab)       vectors -> one web page: the video next to the path through the space
"""
