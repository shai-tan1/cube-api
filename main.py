from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import kociemba
import cv2
import numpy as np

app = FastAPI(title="Cube Goat Logic & Vision Engine")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. KOCIEMBA LOGIC ENGINE ---

class CubeState(BaseModel):
    state: str

@app.post("/api/solve")
async def solve_cube(cube: CubeState):
    if len(cube.state) != 54:
        raise HTTPException(status_code=400, detail="Cube state must be exactly 54 characters.")
    try:
        solution_string = kociemba.solve(cube.state)
        moves = solution_string.split(" ")
        return {"solution": moves}
    except Exception as e:
        raise HTTPException(status_code=400, detail="Unsolvable cube state. Please check your inputs.")

# --- 2. OPENCV VISION ENGINE ---

def classify_color(hsv_array):
    """
    Math to classify OpenCV HSV values into Rubik's Cube colors.
    OpenCV Hue ranges from 0-179, Saturation 0-255, Value 0-255.
    """
    h, s, v = hsv_array[0], hsv_array[1], hsv_array[2]
    
    # Low saturation means it's white (or grey/black shadows)
    if s < 60 and v > 100: 
        return "White"
    
    # Red wraps around the 0 and 180 mark on the Hue cylinder
    if h < 10 or h > 165: 
        return "Red"
    if h < 25: return "Orange"
    if h < 45: return "Yellow"
    if h < 85: return "Green"
    if h < 135: return "Blue"
    
    return "Unknown"

@app.post("/api/vision/extract")
async def extract_colors(file: UploadFile = File(...)):
    # 1. Read the uploaded file into a numpy array
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    
    # 2. Decode the array into an OpenCV image
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # 3. Resize to a perfect 300x300 square to make grid math easy
    img = cv2.resize(img, (300, 300))
    
    # 4. Convert BGR (OpenCV default) to HSV for accurate color detection
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    extracted_colors = []
    cell_size = 100 # Because 300 / 3 = 100 pixels per square

    # 5. Loop through the 3x3 grid
    for row in range(3):
        for col in range(3):
            # Find the exact center pixel of the current square
            cx = col * cell_size + (cell_size // 2)
            cy = row * cell_size + (cell_size // 2)

            # Sample a 20x20 pixel region in the dead center to avoid black grid lines
            region = hsv_img[cy-10:cy+10, cx-10:cx+10]
            
            # Get the median color of that region to ignore glare/dust
            median_hsv = np.median(region, axis=(0,1))
            
            # Pass it to our math function
            color_name = classify_color(median_hsv)
            extracted_colors.append(color_name)

    return {"colors": extracted_colors}

@app.get("/")
async def root():
    return {"status": "Online", "engines": ["Kociemba", "OpenCV"]}
