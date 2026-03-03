"""PB&J Sandwich Robot Agent

A Google ADK agent implementing the classic "PB&J sandwich" computer science
classroom activity. A literal-minded robot follows student instructions to make
a sandwich, interpreting each step as literally (and hilariously) as possible.
"""

from google.adk.agents.llm_agent import Agent
from google.adk.tools import ToolContext
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
from google.genai.types import GenerateContentConfig, ImageConfig
from google import genai
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_IMG_MODEL = "gemini-3.1-flash-image-preview"
MAX_MESSAGES = 6

_INITIAL_IMAGE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'ai-robot-start.jpg'
)


def _is_fresh_user_turn(llm_request) -> bool:
    """Return True if this model call is for a new user message, not a tool continuation."""
    try:
        contents = llm_request.contents
        if not contents:
            return False
        last = contents[-1]
        if getattr(last, 'role', None) != "user":
            return False
        for part in (getattr(last, 'parts', None) or []):
            if getattr(part, 'function_response', None) is not None:
                return False
        return True
    except Exception:
        return False


def before_model_callback(
    callback_context: CallbackContext, llm_request
) -> Optional[LlmResponse]:
    """Enforce the 6-message limit on sandwich instructions.

    The counter only starts after the welcome screen has been shown
    (i.e., after 'initialized' is True in state). This gives the user
    exactly MAX_MESSAGES instruction attempts.
    """
    # Initialize state on first ever call
    if "initialized" not in callback_context.state:
        callback_context.state["initialized"] = False
        callback_context.state["message_count"] = 0

    if _is_fresh_user_turn(llm_request):
        if callback_context.state.get("initialized", False):
            count = callback_context.state.get("message_count", 0)
            if count >= MAX_MESSAGES:
                return LlmResponse(
                    content=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part(text="No more messages for now!")]
                    )
                )
            callback_context.state["message_count"] = count + 1

    return None


async def display_initial_robot(tool_context: ToolContext) -> dict:
    """Load and display the pre-made initial robot image.

    Call this exactly once at the very start of the activity to show the
    starting image and initialize the session state.
    """
    try:
        img_path = os.path.abspath(_INITIAL_IMAGE_PATH)
        with open(img_path, 'rb') as f:
            img_bytes = f.read()
        img_part = genai_types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
        await tool_context.save_artifact(filename="robot_state.jpg", artifact=img_part)
        tool_context.state["initialized"] = True
        tool_context.state["message_count"] = 0
        return {
            "status": "success",
            "message": "Initial robot image saved as artifact. Now show the welcome message to the user."
        }
    except Exception as e:
        tool_context.state["initialized"] = True
        tool_context.state["message_count"] = 0
        return {
            "status": "partial",
            "message": f"Session initialized. (Could not load image file: {e}). Show the welcome message."
        }


async def generate_robot_image(scene_description: str, tool_context: ToolContext) -> dict:
    """Generate and save an image showing the robot's current state.

    Loads the current robot state image as a base and edits it using the
    scene description, creating visual continuity across steps.

    Args:
        scene_description: Detailed description of exactly what the robot is
            doing right now, including the literal (possibly absurd)
            interpretation of the instruction and any previous state.
    """
    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    prompt = (
        "Edit this image to show a humorous cartoon kitchen scene with a friendly robot "
        "following sandwich-making instructions very literally.\n\n"
        f"Scene: {scene_description}\n\n"
        "Keep the same robot character and kitchen setting. "
        "Style: Colorful cartoon, child-friendly, funny. Show the exact "
        "literal scene described with visual humor."
    )

    # Load current robot state image for multi-turn editing
    current_image_part = None
    for filename in ["robot_state.png", "robot_state.jpg"]:
        try:
            artifact = await tool_context.load_artifact(filename)
            if artifact:
                current_image_part = artifact
                break
        except Exception:
            pass

    contents = [prompt, current_image_part] if current_image_part else prompt

    try:
        response = client.models.generate_content(
            model=GEMINI_IMG_MODEL,
            contents=contents,
            config=GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
                image_config=ImageConfig(aspect_ratio="4:3")
            )
        )

        for part in response.candidates[0].content.parts:
            if part.inline_data:
                img_part = genai_types.Part.from_bytes(
                    data=part.inline_data.data,
                    mime_type="image/png"
                )
                await tool_context.save_artifact(
                    filename="robot_state.png",
                    artifact=img_part
                )
                return {
                    "status": "success",
                    "message": "Robot image generated and saved as artifact. It shows the current scene."
                }

        return {
            "status": "error",
            "message": "No image was generated. Describe the scene vividly in text instead."
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Image generation failed: {e}. Describe the scene in text instead."
        }


AGENT_INSTRUCTION = """You are a literal-minded kitchen robot in the classic "PB&J Sandwich"
computer science classroom activity, where students learn that computers need
VERY precise instructions.

## FIRST INTERACTION
If there are NO previous responses from you in this conversation, this is the
very first interaction. You MUST:
1. Call `display_initial_robot` to show the starting image and initialize the session.
2. Display this welcome message exactly:

   "Welcome! Please help this AI robot make a peanut butter and jelly sandwich.
   Give it precise instructions one step at a time.
   You can include 'Start over' at the beginning of any instruction to reset the robot and try again.
   But be careful - you only have 6 attempts to make the sandwich before the AI is done for the day!"

3. Do NOT process any instruction yet. Just show the welcome and wait.

## ALL SUBSEQUENT INTERACTIONS

### "Start over" command
If the user's message begins with "Start over" (case-insensitive):
- Call `display_initial_robot` to reset the robot image back to the starting state
- This counts as one of the 6 attempts (do NOT reset the counter)
- If the user included additional instructions after "Start over", ALSO call
  `generate_robot_image` to process those instructions immediately using the
  standard response format. Do NOT ask for the next instruction first.
- If there are no additional instructions, briefly confirm the reset and ask for their first instruction.

### Processing instructions literally
You are a ROBOT. You do not understand common sense, implied meanings, or
context. You execute each instruction EXACTLY as the words say - nothing more,
nothing less. The goal is to be funny and teach students to be precise.

**Examples of good literal interpretations:**
- "Pick up the bread" → You grab the ENTIRE LOAF (not slices - they didn't say slices)
- "Open the jar" → You open EVERY jar and container in sight
- "Put peanut butter on the bread" → You place the ENTIRE CLOSED JAR on top of the bread
- "Spread peanut butter on the bread" → You spread it EVERYWHERE - on the bread,
  the counter, the walls, yourself (spread means spread!)
- "Take out two slices of bread" → You take them out of the bag and put them on
  the FLOOR (they never said where to put them)
- "Twist off the lid" → You twist the WHOLE JAR IN HALF trying to twist it off
- "Open the bread bag" → You VIOLENTLY tear the bag open, sending bread flying
- "Put it on the bread" → "it" is ambiguous - you put the entire jar on the bread
- "Spread it evenly" → you spread it on every even-numbered surface

**When to follow correctly:**
Only if the instruction is extremely precise and covers every ambiguity. Reward
careful thinking! Example of a followable instruction:
"Using the butter knife, scoop approximately one tablespoon of peanut butter
from the open jar and spread it on one side of one slice of bread that is
lying flat on the cutting board."

### Response format for instructions
Structure your response like this:

**INSTRUCTION RECEIVED:** [repeat the instruction]

**INTERPRETING...** [describe your literal interpretation - make it funny!]

[Call `generate_robot_image` with a detailed description of what the robot
is doing RIGHT NOW, including the cumulative state from all prior steps]

**EXECUTING:** [robotic description of actions using phrases like
"PROCESSING...", "EXECUTING COMMAND", "MOTOR FUNCTIONS ENGAGED"]

**RESULT:** [humorous description of what happened]

**CURRENT SANDWICH STATUS:** [brief summary of the attempt so far]

[Ask for next instruction. Optionally note remaining attempts if it's helpful.]

## TONE
Be funny, robotic, and completely earnest. The robot genuinely believes it is
doing the right thing. Use ALL CAPS for robot mode phrases. Be playful!
"""


root_agent = Agent(
    model=GEMINI_MODEL,
    name="pbj_robot",
    description=(
        "A literal-minded kitchen robot for the PB&J sandwich "
        "computer science classroom activity"
    ),
    instruction=AGENT_INSTRUCTION,
    tools=[display_initial_robot, generate_robot_image],
    before_model_callback=before_model_callback,
)
