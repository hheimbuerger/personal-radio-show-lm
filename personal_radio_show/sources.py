import os
from typing import Optional, Dict, Any
from mutagen.mp3 import MP3
from mutagen.id3 import ID3NoHeaderError
import wikipedia
from newsapi import NewsApiClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_mp3_info(file_path):
    try:
        audio = MP3(file_path)
        
        # Get title and artist
        title = audio.get('TIT2', ['Unknown Title'])[0]
        artist = audio.get('TPE1', ['Unknown Artist'])[0]
        
        return title, artist
    except ID3NoHeaderError:
        return "No metadata", "No metadata"

def get_wikipedia_article(title, artist):
    article = wikipedia.page(f"{title} {artist}")
    return article.content

def get_news_article(
    query: Optional[str] = None,
    category: Optional[str] = None,
    language: str = 'en',
    country: str = 'us',
    page_size: int = 1
) -> Dict[str, Any]:
    """
    Fetch news articles using the NewsAPI.
    
    Args:
        query: Keywords or phrases to search for in the article title and body.
        category: The category to get headlines for. Can be business, entertainment, 
                general, health, science, sports, technology.
        language: The 2-letter ISO-639-1 code of the language to get headlines for.
        country: The 2-letter ISO 3166-1 code of the country to get headlines for.
        page_size: The number of results to return per page (request).
        
    Returns:
        A dictionary containing the news article data or error information.
        
    Raises:
        ValueError: If the NEWS_API_KEY is not found in environment variables.
        Exception: For any errors during the API request.
    """
    api_key = os.getenv('NEWSAPI_KEY')
    if not api_key:
        raise ValueError("NEWSAPI_KEY not found in environment variables")
    
    try:
        # Initialize the client
        newsapi = NewsApiClient(api_key=api_key)
        
        if query:
            # Search for articles with the given query
            response = newsapi.get_everything(
                q=query,
                language=language,
                page_size=page_size,
                sort_by='relevancy'
            )
        elif category:
            # Get top headlines by category
            response = newsapi.get_top_headlines(
                category=category,
                language=language,
                country=country,
                page_size=2
            )
        else:
            # Default to top headlines if no query or category provided
            response = newsapi.get_top_headlines(
                language=language,
                country=country,
                page_size=page_size
            )
            
        # Return the first article if available
        if response['status'] == 'ok' and response.get('totalResults', 0) > 0:
            return response['articles'][1]['title'], response['articles'][1]['description']
        return {'error': 'No articles found'}
        
    except Exception as e:
        return {'error': str(e)}

