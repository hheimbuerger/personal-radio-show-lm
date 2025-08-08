import datetime
import math
import io
from typing import Optional, Tuple, Dict, Any
from zoneinfo import ZoneInfo

from pydub import AudioSegment

from .radio import *
from .sources import *
from .radio import generate_tts_stream

AGENT = "You're a classic FM radio host. Speak in a calm voice, good enunciation, easy to understand and follow. You're casual, unassuming. You want to entertain, but you're aware that you're not the sole focus of the listener's attention."


def speak(
    text: str
) -> AudioSegment:
    """Convert text to speech and return as an AudioSegment.

    Args:
        text: The text to convert to speech.
        voice: The voice to use for speech synthesis. Default is "alloy".
        model: The TTS model to use. Default is "gpt-4o-mini-tts".
        instructions: Optional instructions for the voice.
        speed: Optional speed of the generated speech (0.25 to 4.0).

    Returns:
        AudioSegment: The generated speech as an audio segment.

    Raises:
        Exception: If there's an error generating the speech.
    """
    # Generate the audio stream
    audio_stream = generate_tts_stream(
        text=text,
        voice="ash",
        model="gpt-4o-mini-tts",
        instructions=AGENT
    )

    # Collect all audio chunks into a single bytes object
    audio_data = b''.join(chunk for chunk in audio_stream)

    # Create a file-like object from the audio data
    audio_file = io.BytesIO(audio_data)

    # Convert to AudioSegment (assuming MP3 format from the TTS service)
    return AudioSegment.from_file(audio_file, format="mp3")


def generate_song_announcement(
    filename: str,
    prompt: str,
    agent: Optional[str] = None
) -> str:
    """Generate an announcement script for a song.

    Args:
        filename: Path to the audio file
        prompt: The announcement prompt to use for generating the script
        agent: Optional custom agent configuration. Uses global AGENT if not provided.

    Returns:
        str: The generated announcement script
    """
    if agent is None:
        agent = AGENT

    title, artist = get_mp3_info(filename)
    article = get_wikipedia_article(title, artist)

    script = generate_completion(
        agent=agent,
        prompt=prompt,
        context=[
            f"The song is `{title}` by `{artist}`.",
            f"The corresponding wikipedia article is: {article}",
        ],
    )

    return script


def generate_calendar_announcement(
    prompt: str,
    calendar_name: Optional[str] = None,
    days_ahead: int = 7,
    timezone: str = 'Europe/Berlin',
    agent: Optional[str] = None
) -> Optional[str]:
    """Generate an announcement for the next calendar event.

    Args:
        prompt: The prompt template for the announcement
        calendar_name: Name of the calendar to check. Defaults to 'Family'.
        days_ahead: Number of days to look ahead for events. Defaults to 7.
        timezone: Timezone to use for time calculations. Defaults to 'Europe/Berlin'.
        agent: Optional custom agent configuration. Uses global AGENT if not provided.

    Returns:
        str: The generated announcement, or None if no upcoming events
    """
    if agent is None:
        agent = AGENT

    try:
        # Get the next event
        next_event = get_calendar_events(
            max_results=1,
            days_ahead=days_ahead,
            calendar_name=calendar_name
        )

        if not next_event.get('events'):
            return None

        next_event = next_event['events'][0]
        summary = next_event['summary']

        # Calculate time until event
        event_start = datetime.fromisoformat(
            next_event['start']['dateTime']
        ).astimezone(ZoneInfo(timezone))

        now = datetime.now(ZoneInfo(timezone))
        time_until_hours = math.floor(
            (event_start - now).total_seconds() / 3600
        )

        # Generate the announcement
        announcement = generate_completion(
            agent=agent,
            prompt=prompt,
            context=[
                f"The next event is '{summary}' in {time_until_hours} hours"
            ]
        )

        return announcement

    except Exception as e:
        print(f"Error generating calendar announcement: {e}")
        return None


def generate_news_story(
    category: str = 'technology',
    query: Optional[str] = None,
    language: str = 'en',
    country: str = 'us',
    agent: Optional[str] = None
) -> str:
    """
    Generate a radio-friendly news story from a news article.

    Args:
        category: News category (e.g., 'technology', 'business', 'sports')
        query: Optional search query to find specific news
        language: Language code (default: 'en')
        country: Country code (default: 'us')
        agent: Optional custom agent configuration

    Returns:
        str: Generated news story text
    """
    if agent is None:
        agent = AGENT

    try:
        # Get the news article
        article = get_news_article(
            category=category,
            query=query,
            language=language,
            country=country,
            page_size=2,
        )

        if not article or not all(article):
            # logger.warning("No article found or incomplete article data")
            return ""

        title, description = article

        # Generate a radio-friendly news story
        prompt = """
        Create a short, engaging news story based on
        the following article. Make it sound natural for radio, with a conversational
        tone. Include the key facts, and a smooth conclusion.
        Keep it concise (2 sentences). No greeting, this is just a partial message.

        Article Title: {title}
        Article Description: {description}
        """

        story = generate_completion(
            agent=agent,
            prompt=prompt.format(title=title, description=description),
            context=[
                f"Current date and time: {datetime.now().strftime('%A, %B %d, %Y at %I:%M %p')}",
                f"News category: {category}"
            ]
        )

        return story.strip()

    except Exception as e:
        # logger.error(f"Error generating news story: {e}", exc_info=True)
        return ""


def generate_show():
    # Import token_tracker here to avoid circular imports
    from .radio import token_tracker

    # Enable/disable debug output for token tracking
    token_tracker.set_debug(False)  # Set to True to see detailed usage after each API call

    try:
        segments = [
            speak(generate_completion(f"""
                Say a few words of introduction, it's the start of the show. Greet the listeners.
                Base it on the time of day, which is: '{datetime.now().strftime('%H:%M')}'. Then
                announce that we'll start with some music.
            """, agent=AGENT)),
            1.0,   # 1 second pause
            "music/Björk - H01 - Hunter.mp3",
            speak(generate_song_announcement(
                filename="music/Björk - H01 - Hunter.mp3",
                prompt="""Announce the title and artist of the song that just finished playing.
                Mention some information about it, for example the album it's from and the year
                it was released, and maybe one more interesting fact about it.""",
            )),
            1.0,   # 1 second pause
            speak(generate_calendar_announcement("""
                Say that you want to remind all listeners about their upcoming event,
                then name the event and when this occurs (either the number of hours or
                'in less than an hour' if not even a full hour). This is just a partial message,
                so do not greet! Stick just to the calendar announcement, no fluff.
            """)),
            1.0,   # 1 second pause
            speak(generate_news_story(category='technology')),
            1.0,   # 1 second pause
            speak(generate_song_announcement(
                filename="music/Jamie Cullum - The Pursuit 08 - Mixtape.mp3",
                prompt="""Announce that we're closing out today's show with this final song.
                Name the song and the artist, when it was released, then bid farewell to the
                listeners and sign off leading into the song.""",
            )),
            "music/Jamie Cullum - The Pursuit 08 - Mixtape.mp3",
        ]

        merged_audio = merge(segments, crossfade_duration=0)
        merged_audio.export("sebastians_show.mp3")

    finally:
        # Always show final usage summary
        token_tracker.print_final_summary()


if __name__ == "__main__":
    generate_show()
