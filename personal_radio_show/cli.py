"""Command-line interface for Personal Radio Show LM."""

import argparse
import platform
from typing import Generator
import subprocess
import sys
from datetime import datetime
from typing import List, Optional

from . import __version__
from . import radio


def main(args: Optional[List[str]] = None) -> int:
    """Run the main CLI program.
    
    Args:
        args: Command line arguments. If None, uses sys.argv[1:].
        
    Returns:
        int: Exit code.
    """
    parser = argparse.ArgumentParser(
        description="Personal Radio Show LM - Manage your personal radio shows"
    )
    
    # Add common arguments
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show version and exit",
    )
    
    # Add subparsers for different commands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # OpenAI test commands
    openai_parser = subparsers.add_parser('test-openai', help='Test OpenAI APIs')
    openai_subparsers = openai_parser.add_subparsers(dest='openai_command', help='Available OpenAI API tests')
    
    # Test OpenAI Completion API
    completion_parser = openai_subparsers.add_parser('completion', 
                                                   help='Test the OpenAI Completion API')
    completion_parser.add_argument('--model', type=str, default='gpt-4.1-nano',
                                 help='OpenAI model to use for testing')
    completion_parser.add_argument('--prompt', type=str, 
                                 default='Say this is a test',
                                 help='Prompt to send to the model')
    
    # Test OpenAI TTS API
    tts_parser = openai_subparsers.add_parser('tts', 
                                            help='Test the OpenAI Text-to-Speech API')
    tts_parser.add_argument('--text', type=str, required=True,
                         help='Text to convert to speech')
    tts_parser.add_argument('--voice', type=str, default='alloy',
                         choices=['alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'],
                         help='Voice to use for speech synthesis')
    tts_parser.add_argument('--output', type=str, default='output.mp3',
                         help='Output file path for the generated audio')
    tts_parser.add_argument('--play', action='store_true',
                         help='Play the generated audio file after creation')
    
    # Test Google Calendar API command
    calendar_parser = subparsers.add_parser('test-google-calendar',
                                         help='Test the Google Calendar API by fetching upcoming events')
    calendar_parser.add_argument('--max-results', type=int, default=1,
                              help='Maximum number of events to return (default: 1)')
    calendar_parser.add_argument('--days-ahead', type=int, default=7,
                              help='Number of days to look ahead for events (default: 7)')
    calendar_parser.add_argument('--calendar-name', type=str, default=None,
                              help='Name of the calendar to use (default: primary calendar)')
    
    # Example subcommand
    example_parser = subparsers.add_parser("example", help="Example command")
    example_parser.add_argument("name", help="Name to greet")
    
    # Parse arguments
    parsed_args = parser.parse_args(args)
    
    # Handle commands
    if parsed_args.command == "example":
        print(f"Hello, {parsed_args.name}!")
        return 0
    elif parsed_args.command == 'test-openai':
        if parsed_args.openai_command == 'completion':
            return test_openai_completion_api(parsed_args.model, parsed_args.prompt)
        elif parsed_args.openai_command == 'tts':
            return test_openai_tts_api(
                text=parsed_args.text,
                voice=parsed_args.voice,
                output_path=parsed_args.output,
                play_audio=parsed_args.play
            )
        else:
            print('Please specify an OpenAI API to test: completion or tts')
            return 1
    elif parsed_args.command == 'test-google-calendar':
        return test_google_calendar_api(
            max_results=parsed_args.max_results,
            days_ahead=parsed_args.days_ahead,
            calendar_name=parsed_args.calendar_name
        )
    else:
        print(f"Personal Radio Show LM v{__version__}")
        print("No command specified. Use --help for usage information.")
        return 0


def test_openai_completion_api(model: str, prompt: str) -> int:
    """Test the OpenAI Completion API with a simple completion.
    
    Args:
        model: The OpenAI model to use
        prompt: The prompt to send to the model
        
    Returns:
        int: Exit code (0 for success, non-zero for error)
    """
    try:
        print(f"Sending prompt to {model}...")
        completion = radio.generate_completion(prompt=prompt, model=model)
        
        # Print the response
        print("\nResponse:")
        print(completion)
        return 0
        
    except Exception as e:
        print(f"Error testing OpenAI Completion API: {e}")
        return 1


def _write_stream_to_file(chunk_generator: Generator[bytes, None, None], output_path: str) -> None:
    """Write chunks from a generator to a file.
    
    Args:
        chunk_generator: Generator yielding bytes chunks
        output_path: Path to save the file to
    """
    with open(output_path, 'wb') as f:
        for chunk in chunk_generator:
            f.write(chunk)


def play_audio_file(file_path: str) -> bool:
    """Play an audio file using the default system player.
    
    Args:
        file_path: Path to the audio file to play
        
    Returns:
        bool: True if playback was successful, False otherwise
    """
    try:
        if platform.system() == 'Windows':
            # Use start command on Windows to open with default application
            subprocess.run(['start', 'wmplayer', '/play', '/close', file_path], 
                         shell=True, check=True)
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['afplay', file_path], check=True)
        else:  # Linux and other Unix-like
            subprocess.run(['xdg-open', file_path], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error playing audio: {e}")
        return False
    except Exception as e:
        print(f"Unexpected error playing audio: {e}")
        return False


def test_openai_tts_api(text: str, voice: str, output_path: str, play_audio: bool = False) -> int:
    """Test the OpenAI Text-to-Speech API.
    
    Args:
        text: The text to convert to speech
        voice: The voice to use for speech synthesis
        output_path: Path to save the generated audio file
        play_audio: Whether to play the audio after generation
        
    Returns:
        int: Exit code (0 for success, non-zero for error)
    """
    try:
        print(f"Generating speech with voice: {voice}")
        
        # Get the audio stream from the radio module
        audio_stream = radio.generate_tts_stream(
            text=text,
            voice=voice,
            # speed=0.8,  # Uncomment and adjust as needed
        )
        
        # Save the audio data to a file
        _write_stream_to_file(audio_stream, output_path)
        print(f"Speech saved to: {output_path}")
        
        # Play the audio if requested
        if play_audio:
            print("Playing generated speech...")
            if not play_audio_file(output_path):
                print("Could not play audio. The file was still saved successfully.")

        return 0
    except Exception as e:
        print(f"Error testing OpenAI TTS API: {e}")
        return 1


def test_google_calendar_api(max_results: int = 10, days_ahead: int = 7, calendar_name: Optional[str] = None) -> int:
    """Test the Google Calendar API by fetching events.
    
    Args:
        max_results: Maximum number of events to return (default: 10)
        days_ahead: Number of days to look ahead for events (default: 7)
        calendar_name: Name of the calendar to use (None for primary)
        
    Returns:
        int: Exit code (0 for success, non-zero for error)
    """
    try:
        # Get events using the radio module
        result = radio.get_calendar_events(
            max_results=max_results,
            days_ahead=days_ahead,
            calendar_name=calendar_name
        )
        
        # Print the results with nice formatting
        print(f"\n=== Upcoming events from {result['calendar_name']} ===")
        print(f"Time range: Next {days_ahead} days")
        print(f"Found {result['event_count']} events\n")
        
        if not result['events']:
            print("No upcoming events found.")
        else:
            for i, event in enumerate(result['events'], 1):
                summary = event.get('summary', 'No title')
                start = event.get('start', {})
                end = event.get('end', {})
                
                # Format start and end times
                start_time = start.get('dateTime', start.get('date', 'No time specified'))
                end_time = end.get('dateTime', end.get('date', ''))
                
                # Parse and format the date/time for better display
                try:
                    if 'T' in start_time:
                        # This is a datetime with time
                        dt = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
                        time_str = dt.strftime('%A, %b %d, %Y at %I:%M %p')
                        if end_time:
                            end_dt = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
                            time_str += f" to {end_dt.strftime('%I:%M %p')}"
                    else:
                        # This is an all-day date
                        dt = datetime.fromisoformat(start_time)
                        time_str = dt.strftime('%A, %b %d, %Y (All day)')
                except (ValueError, TypeError):
                    time_str = start_time
                
                location = event.get('location', '')
                
                # Format the output
                print(f"{i}. {summary}")
                print(f"   📅 {time_str}")
                if location:
                    print(f"   📍 {location}")
                
                # Show a preview of the description if it exists
                description = event.get('description', '').strip()
                if description:
                    preview = (description[:100] + '...') if len(description) > 100 else description
                    print(f"   📝 {preview}")
                
                print()  # Add spacing between events
        
        return 0
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please make sure you have set up your Google credentials correctly.")
        return 1
    except Exception as e:
        print(f"❌ Error testing Google Calendar API: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
