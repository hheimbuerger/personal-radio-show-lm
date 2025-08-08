"""Core functionality for Personal Radio Show LM."""

import io
import os
from pathlib import Path
from typing import List, Union, BinaryIO, Optional, cast

from pydub import AudioSegment
from pydub.utils import make_chunks
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Optional, Dict, Any, List, Union, Tuple
import threading

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from openai import OpenAI

# Google Calendar API scopes
SCOPES = ['https://www.googleapis.com/auth/calendar.readonly']

# OpenAI token tracking
class TokenTracker:
    _instance = None
    _lock = threading.Lock()

    # Class-level debug flag
    debug = False

    # Pricing information for different models (per 1M tokens or 1K characters)
    PRICING = {
        # Completion model pricing
        "gpt-4.1-nano": {
            "input_price_per_1m_tokens": 0.10,  # $0.10 per 1M input tokens
            "output_price_per_1m_tokens": 0.40,  # $0.40 per 1M output tokens
            "type": "completion"
        },
        # TTS model pricing
        "gpt-4o-mini-tts": {
            "input_price_per_1m_tokens": 0.60,  # $0.60 per 1M input tokens
            "output_price_per_1k_chars": 0.015,  # $0.015 per 1K output characters
            "chars_per_token_estimate": 4,  # 4 characters per token estimate
            "type": "tts"
        }
    }

    def __new__(cls, debug: bool = False):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(TokenTracker, cls).__new__(cls)
                cls._instance.reset()
        return cls._instance

    def __init__(self, debug: bool = False):
        """Initialize the TokenTracker.

        Args:
            debug: Whether to enable debug output
        """
        self.debug = debug
        self.reset()

    def reset(self):
        """Reset all token and cost counters."""
        self.total_input_tokens = 0  # Includes both completion tokens and TTS chars converted to tokens
        self.total_output_tokens = 0  # Only for completion models
        self.total_audio_chars = 0    # For TTS output characters
        self.total_cost = 0.0         # Total cost across all models

    @classmethod
    def set_debug(cls, enabled: bool) -> None:
        """Enable or disable debug output for all TokenTracker instances.

        Args:
            enabled: Whether to enable debug output
        """
        cls.debug = enabled

    def print_final_summary(self) -> None:
        """Print a final summary of all token usage and costs."""
        usage = self.get_usage()
        print("\n" + "="*50)
        print("FINAL USAGE SUMMARY")
        print("="*50)
        print(f"Total tokens processed: {usage['input_tokens']:,} in, {usage['output_tokens']:,} out")
        print(f"Total audio generated: {usage['audio_chars']:,} chars (est. {usage['audio_chars']/1_000:.1f} seconds)")
        print(f"Total cost: ${usage['total_cost']:.6f}")
        print("="*50)

    def add_usage(self, model: str, input_units: int, output_units: int = 0) -> float:
        """
        Track token or character usage and calculate costs.

        Args:
            model: The model used for the request
            input_units: For TTS: number of characters; For completion: number of input tokens
            output_units: For TTS: number of output characters; For completion: number of output tokens

        Returns:
            float: The cost in dollars for this usage

        Raises:
            ValueError: If the model is not found in the pricing table
        """
        if model not in self.PRICING:
            raise ValueError(f"Unknown model: {model}")

        with self._lock:
            pricing = self.PRICING[model]

            if pricing["type"] == "tts":
                # For TTS, input_units are characters - convert to estimated tokens
                input_tokens = input_units / pricing["chars_per_token_estimate"]

                # Calculate costs
                input_cost = (input_tokens / 1_000_000) * pricing["input_price_per_1m_tokens"]
                output_cost = (output_units / 1_000) * pricing["output_price_per_1k_chars"]
                total_cost = input_cost + output_cost

                # Update totals (convert TTS input chars to tokens for aggregation)
                self.total_input_tokens += int(input_tokens)
                self.total_audio_chars += output_units

            elif pricing["type"] == "completion":
                # For completion models, input_units and output_units are tokens
                input_cost = (input_units / 1_000_000) * pricing["input_price_per_1m_tokens"]
                output_cost = (output_units / 1_000_000) * pricing["output_price_per_1m_tokens"]
                total_cost = input_cost + output_cost

                # Update totals
                self.total_input_tokens += input_units
                self.total_output_tokens += output_units

            # Update total cost
            self.total_cost += total_cost

            # Print unified debug info if debug is enabled
            if self.debug:
                print(f"\n[Usage Update]")
                print(f"  Model: {model}")
                if pricing["type"] == "tts":
                    print(f"  Input: {input_units} chars (est. {int(input_tokens)} tokens) = ${input_cost:.6f}")
                    print(f"  Audio: {output_units} chars (est. {(output_units / 1_000):.1f} minutes)= ${output_cost:.6f}")
                else:
                    print(f"  Input: {input_units} tokens = ${input_cost:.6f}")
                    print(f"  Output: {output_units} tokens = ${output_cost:.6f}")
                print(f"  Cost: ${total_cost:.6f}")
                print(f"  Running totals:")
                print(f"  - Input: {self.total_input_tokens} tokens")
                print(f"  - Output: {self.total_output_tokens} tokens")
                print(f"  - Audio: {self.total_audio_chars} chars")
                print(f"  - Total cost: ${self.total_cost:.6f}")

            return total_cost

    def get_usage(self):
        """
        Get aggregated usage statistics.

        Returns:
            dict: Dictionary containing:
                - total_cost (float): Total cost in USD
                - input_tokens (int): Total input tokens (including TTS input converted to tokens)
                - output_tokens (int): Total output tokens (from completion models)
                - audio_chars (int): Total audio characters (from TTS output)
        """
        return {
            "total_cost": self.total_cost,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "audio_chars": self.total_audio_chars
        }

    def reset_usage(self):
        """Reset all usage statistics."""
        self.reset()

# Create a singleton instance
token_tracker = TokenTracker()


def generate_completion(
    prompt: str,
    model: str = "gpt-4.1-nano",
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    agent: Optional[str] = None,
    context: Optional[List[str]] = None,
    **kwargs
) -> str:
    """Generate a completion using the OpenAI API with token usage tracking.

    Args:
        prompt: The prompt to send to the model
        model: The model to use (default: gpt-4.1-nano)
        temperature: Controls randomness (0.0 to 2.0)
        max_tokens: Maximum number of tokens to generate
        **kwargs: Additional arguments to pass to the API call

    Returns:
        str: The generated completion text
    """
    client = OpenAI()

    # Prepare the messages with agent as system message and user prompt
    messages = []

    # Add agent as system message if provided
    if agent:
        messages.append({"role": "system", "content": agent})

    # Add the user prompt
    if isinstance(prompt, str):
        messages.append({"role": "user", "content": prompt})
    else:
        # If prompt is already a list of messages, extend the messages list
        messages.extend(prompt)

    # Add context if provided
    if context:
        for item in context:
            messages.append({"role": "user", "content": item})

    # Prepare the request parameters
    params = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        **kwargs
    }

    if max_tokens is not None:
        params["max_tokens"] = max_tokens

    # Make the API call
    response = client.chat.completions.create(**params)

    # Extract the completion text
    completion_text = response.choices[0].message.content

    # Track token usage
    if hasattr(response, 'usage'):
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens

        token_tracker.add_usage(
            model=model,
            input_units=prompt_tokens,
            output_units=completion_tokens
        )

    return completion_text


def generate_tts_stream(
    text: str,
    voice: str = "shimmer",
    model: str = "gpt-4o-mini-tts",
    instructions: Optional[str] = None,
    speed: Optional[float] = None
) -> Generator[bytes, None, None]:
    """Generate speech from text using OpenAI's TTS API with streaming.

    Args:
        text: The text to convert to speech
        voice: The voice to use for speech synthesis
        model: The TTS model to use (default: gpt-4o-mini-tts)
        instructions: Instructions for the voice (if supported by the model)
        speed: Speed of the generated speech (0.25 to 4.0)

    Yields:
        bytes: Chunks of audio data

    Raises:
        Exception: If there's an error generating the speech
    """
    client = OpenAI()

    # Track TTS usage based on character count
    char_count = len(text)
    # For TTS, both input and output are characters
    token_tracker.add_usage(model=model, input_units=char_count, output_units=char_count)

    # Prepare the request parameters
    params = {
        "model": model,
        "voice": voice,
        "input": text,
        "response_format": "mp3",
    }

    if instructions is not None:
        params["instructions"] = instructions
    if speed is not None:
        params["speed"] = speed

    # Make the streaming request
    try:
        with client.audio.speech.with_streaming_response.create(**params) as response:
            for chunk in response.iter_bytes():
                if chunk:
                    yield chunk
    except Exception as e:
        raise Exception(f"Error generating speech: {e}")

def get_calendar_events(
    max_results: int = 10,
    days_ahead: int = 365,
    calendar_name: Optional[str] = None
) -> Dict[str, Any]:
    """Fetch upcoming events from Google Calendar.

    Args:
        max_results: Maximum number of events to return
        days_ahead: Number of days to look ahead for events
        calendar_name: Name of the calendar to use (None for primary)

    Returns:
        dict: Dictionary containing calendar events and metadata
    """
    # Set up paths
    env_dir = Path('.env.d')
    token_path = env_dir / 'token.json'
    credentials_path = env_dir / 'credentials.json'

    # Ensure the .env.d directory exists
    env_dir.mkdir(exist_ok=True)

    if not credentials_path.exists():
        raise FileNotFoundError(f"Google credentials file not found at {credentials_path}")

    creds = None

    # The file token.json stores the user's access and refresh tokens
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(credentials_path),
                SCOPES
            )
            creds = flow.run_local_server(port=0)

        # Save the credentials for the next run
        with open(token_path, 'w') as token:
            token.write(creds.to_json())

    # Build the calendar service
    service = build('calendar', 'v3', credentials=creds)

    # Call the Calendar API
    now = datetime.utcnow().isoformat() + 'Z'  # 'Z' indicates UTC time
    end_time = (datetime.utcnow() + timedelta(days=days_ahead)).isoformat() + 'Z'

    # Determine which calendar to use
    calendar_id = 'primary'
    if calendar_name:
        # List all available calendars
        calendar_list = service.calendarList().list().execute()
        for calendar in calendar_list.get('items', []):
            if calendar['summary'] == calendar_name:
                calendar_id = calendar['id']
                break
        else:
            print(f"Warning: Calendar '{calendar_name}' not found. Using primary calendar.")

    # Get the events
    events_result = service.events().list(
        calendarId=calendar_id,
        timeMin=now,
        timeMax=end_time,
        maxResults=max_results,
        singleEvents=True,
        orderBy='startTime'
    ).execute()

    # Return the raw events data
    return {
        'events': events_result.get('items', []),
        'calendar_name': calendar_name or 'primary',
    }


def get_openai_usage() -> Dict[str, float]:
    """Get current OpenAI token usage and cost statistics.

    Returns:
        dict: Dictionary containing token counts and total cost
    """
    return token_tracker.get_usage()


def reset_openai_usage() -> None:
    """Reset the OpenAI token usage counters."""
    token_tracker.reset()


def merge(
    audio_inputs: List[Union[str, bytes, BinaryIO, AudioSegment, int, float]],
    crossfade_duration: int = 1000,
    format: str = "mp3",
    sample_rate: int = 44100,
    channels: int = 2
) -> AudioSegment:
    """Merge multiple audio inputs with crossfade between them.

    Args:
        audio_inputs: List of audio inputs. Can be:
                    - str: Path to an audio file
                    - bytes: Raw audio data
                    - BinaryIO: File-like object with audio data
                    - AudioSegment: pydub AudioSegment object
                    - int/float: Duration of silence in seconds
        crossfade_duration: Duration of crossfade between audio segments in milliseconds.
                          Default is 1000ms (1 second).
        format: Format of the input audio if input is bytes or file-like object.
              Default is 'mp3'.
        sample_rate: Sample rate to use for generated silence. Default is 44100 Hz.
        channels: Number of channels to use for generated silence. Default is 2 (stereo).

    Returns:
        AudioSegment: A single AudioSegment containing all input audio merged together
                    with crossfades between segments.

    Raises:
        ValueError: If no audio inputs are provided or invalid numeric value for silence.
        Exception: For any issues loading or processing the audio.
    """
    if not audio_inputs:
        raise ValueError("At least one audio input must be provided")

    # Convert all inputs to AudioSegment objects
    segments: List[AudioSegment] = []

    for audio_input in audio_inputs:
        try:
            if isinstance(audio_input, (int, float)):
                # Handle numeric input as seconds of silence
                silence_duration = float(audio_input)
                if silence_duration < 0:
                    raise ValueError(f"Silence duration must be non-negative, got {silence_duration}")
                segment = AudioSegment.silent(
                    duration=int(silence_duration * 1000),  # Convert to milliseconds
                    frame_rate=sample_rate
                ).set_channels(channels)
            elif isinstance(audio_input, str):
                # Handle file path
                if not os.path.exists(audio_input):
                    raise FileNotFoundError(f"Audio file not found: {audio_input}")
                segment = AudioSegment.from_file(audio_input)
            elif isinstance(audio_input, bytes):
                # Handle bytes
                segment = AudioSegment.from_file(io.BytesIO(audio_input), format=format)
            elif hasattr(audio_input, 'read') and hasattr(audio_input, 'seek'):
                # Handle file-like objects
                audio_input.seek(0)  # Ensure we're at the start
                segment = AudioSegment.from_file(cast(BinaryIO, audio_input), format=format)
            elif isinstance(audio_input, AudioSegment):
                # Already an AudioSegment
                segment = audio_input
            else:
                supported_types = "str (file path), bytes, file-like object, AudioSegment, or int/float (seconds of silence)"
                raise ValueError(f"Unsupported audio input type: {type(audio_input)}. Expected one of: {supported_types}")

            segments.append(segment)

        except Exception as e:
            raise Exception(f"Error processing audio input: {e}")

    if not segments:
        raise ValueError("No valid audio segments to merge")

    # Start with the first segment
    merged = segments[0]

    # Merge remaining segments with crossfade
    for next_segment in segments[1:]:
        # Ensure both segments have the same number of channels and sample rate
        if merged.channels != next_segment.channels:
            next_segment = next_segment.set_channels(merged.channels)
        if merged.frame_rate != next_segment.frame_rate:
            next_segment = next_segment.set_frame_rate(merged.frame_rate)

        # Calculate actual crossfade duration (can't be longer than either segment)
        actual_crossfade = min(
            crossfade_duration,
            len(merged) - 10,  # Leave at least 10ms at the end
            len(next_segment) - 10  # Leave at least 10ms at the start
        )

        if actual_crossfade > 0:
            merged = merged.append(next_segment, crossfade=actual_crossfade)
        else:
            # If crossfade isn't possible, just append without it
            merged = merged + next_segment

    return merged
