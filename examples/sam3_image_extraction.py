# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Script to extract specific components from an image using SAM 3.
First detects and splits multiple characters in the image, then extracts components
(head, left sleeve, right sleeve, and shoe) for each character separately.
"""

import os
import numpy as np
import torch
from PIL import Image

# Try to import post-processing libraries
try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not available. Mask post-processing will be limited.")

try:
    from skimage import morphology
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("Warning: scikit-image not available. Some mask post-processing features will be disabled.")

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def clean_mask(mask_np, fill_holes=True, remove_small_objects=True, smooth_boundary=True):
    """
    Post-process mask to fill holes, remove small disconnected regions, and smooth boundaries.
    
    Args:
        mask_np: Boolean numpy array of shape (H, W)
        fill_holes: Whether to fill holes in the mask
        remove_small_objects: Whether to remove small disconnected regions
        smooth_boundary: Whether to smooth the mask boundary using morphological operations
    
    Returns:
        Cleaned boolean mask
    """
    # Convert to uint8 for processing
    mask_uint8 = mask_np.astype(np.uint8)
    
    # Fill holes: use binary_fill_holes to fill internal holes
    if fill_holes and HAS_SCIPY:
        mask_uint8 = ndimage.binary_fill_holes(mask_uint8).astype(np.uint8)
    
    # Remove small disconnected objects (sprinkles)
    if remove_small_objects and HAS_SKIMAGE:
        # Calculate a reasonable min_size based on mask area (e.g., 1% of total mask area)
        mask_area = np.sum(mask_uint8)
        min_size = max(100, int(mask_area * 0.01))  # At least 100 pixels or 1% of mask area
        mask_uint8 = morphology.remove_small_objects(
            mask_uint8.astype(bool), 
            min_size=min_size,
            connectivity=2
        ).astype(np.uint8)
    
    # Smooth boundary using morphological closing and opening
    if smooth_boundary and HAS_SKIMAGE:
        # Use a small structuring element for smoothing
        # Closing: fills small gaps and holes
        # Opening: removes small protrusions
        selem = morphology.disk(2)  # 2-pixel radius disk
        mask_uint8 = morphology.binary_closing(mask_uint8, selem).astype(np.uint8)
        mask_uint8 = morphology.binary_opening(mask_uint8, selem).astype(np.uint8)
    elif smooth_boundary and HAS_SCIPY:
        # Fallback using scipy's binary operations
        # Create a simple structuring element
        structure = np.ones((3, 3), dtype=np.uint8)
        mask_uint8 = ndimage.binary_closing(mask_uint8, structure).astype(np.uint8)
        mask_uint8 = ndimage.binary_opening(mask_uint8, structure).astype(np.uint8)
    
    return mask_uint8.astype(bool)


def extract_component_with_mask(image, mask, output_path):
    """
    Extract a component from an image using a mask and save it with transparent background.
    
    Args:
        image: PIL Image
        mask: Boolean mask tensor of shape (H, W)
        output_path: Path to save the extracted component
    """
    # Convert image to numpy array
    img_array = np.array(image)
    
    # Convert mask to numpy (ensure it's boolean and on CPU)
    if isinstance(mask, torch.Tensor):
        mask_np = mask.cpu().numpy().astype(bool)
    else:
        mask_np = np.array(mask).astype(bool)
    
    # Ensure mask matches image dimensions
    if mask_np.shape != img_array.shape[:2]:
        # Resize mask if needed
        from PIL import Image as PILImage
        mask_pil = PILImage.fromarray(mask_np.astype(np.uint8) * 255)
        mask_pil = mask_pil.resize((img_array.shape[1], img_array.shape[0]), PILImage.NEAREST)
        mask_np = np.array(mask_pil) > 0
    
    # Clean the mask: fill holes, remove small objects, smooth boundary
    mask_np = clean_mask(mask_np, fill_holes=True, remove_small_objects=True, smooth_boundary=True)
    
    # Create RGBA image with transparent background
    if img_array.shape[2] == 3:
        # Convert RGB to RGBA
        img_rgba = np.zeros((img_array.shape[0], img_array.shape[1], 4), dtype=np.uint8)
        img_rgba[:, :, :3] = img_array
        img_rgba[:, :, 3] = 255  # Fully opaque by default
    else:
        img_rgba = img_array.copy()
    
    # Set alpha channel to 0 where mask is False
    img_rgba[:, :, 3] = np.where(mask_np, 255, 0)
    
    # Create PIL Image and save
    extracted_img = Image.fromarray(img_rgba, 'RGBA')
    extracted_img.save(output_path, 'PNG')
    print(f"Saved extracted component to: {output_path}")


def extract_character_image(image, box):
    """
    Extract a character from the original image using a bounding box.
    
    Args:
        image: PIL Image (original full image)
        box: Bounding box tensor in XYXY format [x0, y0, x1, y1]
    
    Returns:
        PIL Image (cropped character image)
    """
    # Convert box to integers and ensure it's within image bounds
    x0, y0, x1, y1 = box.cpu().numpy().astype(int)
    width, height = image.size
    
    # Clamp coordinates to image bounds
    x0 = max(0, min(x0, width))
    y0 = max(0, min(y0, height))
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    
    # Crop the image
    cropped = image.crop((x0, y0, x1, y1))
    return cropped


def extract_components_for_character(processor, character_image, character_idx, output_dir, components):
    """
    Extract components from a single character image.
    
    Args:
        processor: Sam3Processor instance
        character_image: PIL Image of a single character
        character_idx: Index of the character (for naming output files)
        output_dir: Base output directory
        components: Dictionary of component names and their text prompts
    """
    # Create subdirectory for this character
    char_output_dir = os.path.join(output_dir, f"character_{character_idx}")
    os.makedirs(char_output_dir, exist_ok=True)
    
    # Set image in processor
    inference_state = processor.set_image(character_image)
    
    # Extract each component for this character
    for component_name, text_prompt in components.items():
        print(f"  Extracting {component_name} with prompt: '{text_prompt}'...")
        
        # Reset prompts and set text prompt
        processor.reset_all_prompts(inference_state)
        inference_state = processor.set_text_prompt(
            state=inference_state, 
            prompt=text_prompt
        )
        
        # Get masks, boxes, and scores
        masks = inference_state["masks"]  # Shape: (N, 1, H, W) or (N, H, W)
        scores = inference_state["scores"]  # Shape: (N,)
        
        if len(masks) == 0:
            print(f"    Warning: No masks found for {component_name}")
            continue
        
        # For shoes, combine all masks into one
        if component_name == "shoes":
            print(f"    Found {len(masks)} shoe mask(s), combining them...")
            
            # Combine all shoe masks using logical OR
            combined_mask = None
            for i, mask in enumerate(masks):
                # Squeeze if needed
                mask_squeezed = mask
                while mask_squeezed.dim() > 2:
                    mask_squeezed = mask_squeezed.squeeze(0)
                
                if combined_mask is None:
                    combined_mask = mask_squeezed.clone()
                else:
                    # Combine masks using logical OR
                    combined_mask = combined_mask | mask_squeezed
                
                print(f"      Added shoe mask {i+1} with score {scores[i]:.4f}")
            
            # Extract and save combined shoes
            output_path = os.path.join(char_output_dir, f"{component_name}.png")
            extract_component_with_mask(character_image, combined_mask, output_path)
        else:
            # For other components, use the mask with highest score
            best_idx = torch.argmax(scores).item()
            best_mask = masks[best_idx]
            
            # Squeeze if needed (remove channel dimension if present)
            # Masks are typically (1, H, W) or (H, W) after indexing
            while best_mask.dim() > 2:
                best_mask = best_mask.squeeze(0)
            
            print(f"    Found {len(masks)} mask(s), using mask {best_idx} with score {scores[best_idx]:.4f}")
            
            # Extract and save component
            output_path = os.path.join(char_output_dir, f"{component_name}.png")
            extract_component_with_mask(character_image, best_mask, output_path)


def extract_components():
    """Main function to extract components from the image."""
    # Setup paths
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    image_path = f"{sam3_root}/assets/images/char1.jpg"
    
    # Define components to extract with their text prompts
    components = {
        "head": "head with ears",
        "left_sleeve": "left sleeve",
        "right_sleeve": "right sleeve",
        "shoes": "black shoes",
        "body": "green body",
        "left_hand": "left hand",
        "right_hand": "right hand",
    }
    
    # Build model
    print("Building SAM 3 model...")
    bpe_path = f"{sam3_root}/assets/bpe_simple_vocab_16e6.txt.gz"
    model = build_sam3_image_model(bpe_path=bpe_path)
    
    # Create processor
    processor = Sam3Processor(model, confidence_threshold=0.5)
    
    # Load image
    print(f"Loading image from: {image_path}")
    original_image = Image.open(image_path)
    width, height = original_image.size
    print(f"Image size: {width}x{height}")
    
    # Step 1: Detect all characters in the image
    print("\nStep 1: Detecting characters in the image...")
    inference_state = processor.set_image(original_image)
    processor.reset_all_prompts(inference_state)
    
    # Use text prompt to detect characters/people
    inference_state = processor.set_text_prompt(
        state=inference_state,
        prompt="person"
    )
    
    # Get character masks, boxes, and scores
    char_masks = inference_state["masks"]
    char_boxes = inference_state["boxes"]  # Shape: (N, 4) in XYXY format
    char_scores = inference_state["scores"]
    
    if len(char_masks) == 0:
        print("Warning: No characters detected in the image. Trying alternative prompt...")
        # Try alternative prompts
        for alt_prompt in ["character", "human", "people"]:
            processor.reset_all_prompts(inference_state)
            inference_state = processor.set_text_prompt(
                state=inference_state,
                prompt=alt_prompt
            )
            char_masks = inference_state["masks"]
            char_boxes = inference_state["boxes"]
            char_scores = inference_state["scores"]
            if len(char_masks) > 0:
                print(f"Found characters using prompt: '{alt_prompt}'")
                break
    
    if len(char_masks) == 0:
        print("Error: Could not detect any characters in the image.")
        return
    
    print(f"Found {len(char_masks)} character(s) in the image")
    
    # Create output directory in project root
    project_root = os.path.dirname(os.path.dirname(__file__))  # Go up from examples/ to project root
    output_dir = os.path.join(project_root, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 2: Extract each character and process components separately
    print("\nStep 2: Extracting components for each character...")
    for char_idx in range(len(char_masks)):
        print(f"\nProcessing character {char_idx + 1}/{len(char_masks)}...")
        
        # Get bounding box for this character
        char_box = char_boxes[char_idx]  # [x0, y0, x1, y1]
        print(f"  Character bounding box: {char_box.cpu().numpy()}")
        print(f"  Character score: {char_scores[char_idx]:.4f}")
        
        # Extract character image using bounding box
        character_image = extract_character_image(original_image, char_box)
        print(f"  Character image size: {character_image.size}")
        
        # Save the full character image for reference
        char_image_path = os.path.join(output_dir, f"character_{char_idx + 1}_full.png")
        character_image.save(char_image_path)
        print(f"  Saved full character image to: {char_image_path}")
        
        # Extract components for this character
        extract_components_for_character(
            processor, 
            character_image, 
            char_idx + 1,  # Use 1-indexed for naming
            output_dir, 
            components
        )
    
    print(f"\nAll components extracted to: {output_dir}")


if __name__ == "__main__":
    # Setup torch for GPU if available
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Use bfloat16 for inference on GPU
        with torch.autocast("cuda", dtype=torch.bfloat16):
            extract_components()
    else:
        # Run on CPU
        print("CUDA not available, running on CPU...")
        extract_components()

