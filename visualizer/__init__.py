"""
Door Homography Visualizer (new parallel path).

Select a house image + a door image, detect the doorway via GPT-4o vision,
warp the cropped door onto the doorway with OpenCV homography, then optionally
AI-relight the composite while keeping door pixels intact.

This package is fully independent of the existing RAG design pipeline.
"""
