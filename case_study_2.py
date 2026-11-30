#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re
import json
from scipy import stats
from ast import literal_eval
from inspect import getsource
from pathlib import Path
import streamlit as st
from plotly.subplots import make_subplots
import itertools
st.set_page_config(layout="wide")

pd.options.plotting.backend = "plotly"

data_dir = Path(__file__).resolve().parent
preview_rows = 100
popularity_levels = ['Popular', 'Unpopular']

@st.cache_resource
def load_spotify():
    return pd.read_csv(data_dir / 'spotify_github.bz2', compression='bz2', low_memory=False)

# Page logic treats the shared dataset as read-only.
spotify = load_spotify()

color_list=["#ff0000","#00ffff","#0000ff","#ccff33","#663300","#000000","#ff8080","#ff6600","#ffff00","#ff9999","#8080ff","#00ccff","#40ff00","#ffc61a","#000099","#994d00","#006600","#6600cc","#ff9900","#8533ff","#4700b3","#9933ff","#669900","#009900","#ff00ff","#ff99ff","#ff0066","#ffffff","#666699","#996633"]

level_order_dict = {k:['High','Decent','Low'] for k in spotify.columns if '_level' in k}

order_dict={"release_month":["January","February","March","April","May","June","July","August","September","October","November","December"],
            "art_pop_level":["Popular","Unpopular"]}
order_dict.update(level_order_dict)

num_dict = {'acousticness':'Acousticness',
            'album_popularity':'Album Popularity',
            'artist_popularity':'Artist Popularity',
            'danceability':'Danceability',
            'duration_sec':'Duration (in seconds)',
            'energy':'Energy',
            'followers':'Number of Followers',
            'instrumentalness':'Instrumentalness',
            'liveness':'Liveness',
            'loudness':'Loudness',
            'release_year':'Released Year',
            'speechiness':'Speechiness',
            'tempo':'Tempo',
            'total_tracks':'Total Tracks',
            'track_number':'Track Number',
            'track_popularity':'Track Popularity',
            'valence':'Valence'
            }


cat_dict = {'acousticness_level':'Level of Acousticness',
            'album_type':'Album or Single',
            'artist_0':'Main Artist',
            'art_pop_level':'Artist Popularity Level',
            'danceability_level':'Level of Danceability',
            'energy_level':'Level of Energy',
            'explicit':'Explicit',
            'genres':'Genre',
            'key':'Key of the Song',
            'liveness_level':'Level of Liveness',
            'loudness_level':'Level of Loudness',
            'main_label':'Main Label',
            'mode':'Mode of the Song',
            'release_month':'Month of Release',
            'speechiness_level':'Level of Speechiness',
            'valence_level':'Level of Valence',
            'time_signature':'Time Signature'
            }


metrics_dict = {'acousticness':'Acousticness',
                'danceability':'Danceability',
                'energy':'Energy',
                'instrumentalness':'Instrumentalness',
                'liveness':'Liveness',
                'loudness':'Loudness',
                'speechiness':'Speechiness',
                'valence':'Valence'
                }

others_dict = {'album_popularity':'Album Popularity',
               'duration_sec':'Duration (in seconds)',
               'followers':'Number of Followers',
               'release_year':'Released Year',
               'tempo':'Tempo',
               'track_number':'Track Number',
               'track_popularity':'Track Popularity'
               }

all_dict = metrics_dict.copy()
all_dict.update(others_dict)


all_cols_dict = num_dict.copy()
all_cols_dict.update(cat_dict)
all_cols_dict.update({'track_name':'Song Title', 'artist_0':'Main Artist'})
all_cols_dict.update({'percent':'Percent', 'count':'Count'})


highly_correlated_metrics = np.setdiff1d(list(metrics_dict.values()), ['Acousticness','Instrumentalness','Loudness','Speechiness','Valence'])
highly_correlated_others = np.setdiff1d(list(others_dict.values()), ['Duration (in seconds)','Released Year','Tempo','Track Number'])
highly_correlated = list(highly_correlated_metrics) + list(highly_correlated_others)
numeric_columns_by_title = {title: column for column, title in all_dict.items()}



def fit_distribution(data):
    # estimate parameters
    mu = np.mean(data)
    sigma = np.std(data)
    # fit distribution
    dist = stats.norm(mu, sigma)
    return dist


def naive_bayes(df, predictors, tv='art_pop_level'):
    schema = df.head(0)
    num_cols = set(schema.select_dtypes(include='number')) - {
        'artist_popularity', 'duration_ms', 'released_day', 'rn', 'total_tracks',
    }
    cat_cols = set(schema.select_dtypes(include=['category', 'object'])) - {
        'album_id', 'album_name', 'artists', 'artist_genres', 'artist_id',
        'artist_1', 'artist_2', 'artist_3', 'artist_4', 'genre_0', 'genre_1',
        'genre_2', 'genre_3', 'genre_4', 'label', 'name', 'release_date',
        'track_id', 'track_name', 'analysis_url', 'uri', 'type', 'track_href',
    }
    supported_columns = num_cols | cat_cols
    predictors = [column for column in dict.fromkeys(predictors) if column in supported_columns]
    labels = df[tv].reset_index(drop=True)
    if not predictors:
        return pd.DataFrame({'Predicted': np.nan, 'Actual': labels}), 0.0
    priors = labels.value_counts(normalize=True)
    class_scores = []
    for level in popularity_levels:
        class_mask = df[tv].eq(level)
        scores = np.ones(len(df))
        for column in predictors:
            class_values = df.loc[class_mask, column]
            if column in num_cols:
                likelihood = fit_distribution(class_values).pdf(df[column])
            else:
                frequencies = class_values.value_counts(normalize=True)
                likelihood = df[column].map(frequencies).to_numpy(dtype=float)
            # Preserve the original product's treatment of missing likelihoods.
            scores *= np.where(np.isnan(likelihood), 1.0, likelihood)
        class_scores.append(scores * priors.loc[level])
    predicted = np.where(class_scores[0] > class_scores[1], 'Popular', 'Unpopular')
    results = pd.DataFrame({'Predicted': predicted, 'Actual': labels})
    return results, (results['Predicted'] == results['Actual']).mean()


def show_prediction_preview(container, predictors):
    predicted, accuracy = naive_bayes(spotify, predictors)
    container.markdown(f"Accuracy: {accuracy:.4%} across {len(predicted):,} rows.")
    container.caption(f"Prediction preview · First {min(len(predicted), preview_rows)} rows")
    container.dataframe(predicted.head(preview_rows))


def popularity_box_plots(columns, titles, width, height):
    # Plotly only needs summary statistics to draw each box.
    columns_per_row = min(3, len(columns))
    fig = make_subplots(
        rows=(len(columns) + columns_per_row - 1) // columns_per_row,
        cols=columns_per_row,
        subplot_titles=titles if len(columns) > 1 else None,
    )
    for index, column in enumerate(columns):
        row, col = divmod(index, columns_per_row)
        for level, color in zip(popularity_levels, color_list):
            values = spotify.loc[spotify['art_pop_level'].eq(level), column].dropna()
            if values.empty:
                continue
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            fig.add_trace(
                go.Box(
                    name=level, legendgroup=level, showlegend=index == 0,
                    q1=[q1], median=[median], q3=[q3], mean=[values.mean()],
                    lowerfence=[values[values.ge(q1 - 1.5 * iqr)].min()],
                    upperfence=[values[values.le(q3 + 1.5 * iqr)].max()],
                    marker_color=color,
                ),
                row=row + 1, col=col + 1,
            )
    fig.update_layout(width=width, height=height)
    return fig


navigation_options = [
    'Abstract', 'Background Information', 'Data Cleaning', 'Exploratory Analysis',
    'Testing Naive Bayes Predictions', 'Data Analysis', 'Conclusion', 'Bibliography',
]
selected = st.sidebar.radio('Navigation Pane', navigation_options)


# Bootstrap Icons, rasterized into a single embedded PNG (MIT license).
# Copyright (c) 2019-2024 The Bootstrap Authors
# https://github.com/twbs/icons/blob/main/LICENSE
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
navigation_icon_sprite = (
    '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'
)
# The navigation is the only radio widget in the sidebar.
navigation_selector = '[data-testid="stSidebar"] [data-testid="stRadio"]'
active_navigation_item = navigation_options.index(selected) + 1
st.sidebar.markdown(
    """
<style>
__NAV__ {
    --navigation-icons: url("data:image/png;base64,__SPRITE__");
    --navigation-highlight: #ff4b4b;
    width: 100%;
    padding: 16px;
    color: #fafafa;
    background-color: #0e1117;
    border-radius: 8px;
}
__NAV__ [data-testid="stWidgetLabel"] {
    --icon-width: 24px;
    --icon-sheet-width: 192px;
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    margin: 0 0 8px;
    padding: 0 min(12px, 3%) 8px;
    color: #fafafa;
    border-bottom: 1px solid rgba(250, 250, 250, 0.25);
}
__NAV__ [data-testid="stWidgetLabel"] p,
__NAV__ label[data-baseweb="radio"] p {
    color: #fafafa;
    font-family: Avenir, Helvetica, Arial, sans-serif;
    font-weight: 400;
    line-height: 1.5;
}
__NAV__ [data-testid="stWidgetLabel"] p {
    font-size: 24px;
}
__NAV__ [role="radiogroup"] {
    gap: 8px;
}
__NAV__ label[data-baseweb="radio"] {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 8px;
    width: 100%;
    min-height: 40px;
    margin: 0;
    padding-block: 8px;
    padding-inline: clamp(8px, calc((100% - 220px) / 2), 16px);
    color: #fafafa;
    border-radius: 6px;
    cursor: pointer;
}
__NAV__ label[data-baseweb="radio"] p {
    font-size: 16px;
}
__NAV__ label[data-baseweb="radio"] > div:first-child {
    display: none;
}
__NAV__ label[data-baseweb="radio"] > input + div {
    margin: 0;
    padding: 0;
}
__NAV__ label[data-baseweb="radio"]:hover {
    background-color: rgba(128, 128, 128, 0.14);
}
__NAV__ label[data-baseweb="radio"]:nth-child(__ACTIVE__) {
    color: #fff;
    background-color: var(--navigation-highlight);
}
__NAV__ label[data-baseweb="radio"]:nth-child(__ACTIVE__) p {
    color: #fff;
    font-weight: 900;
}
__NAV__ label[data-baseweb="radio"]:focus-within {
    outline: 2px solid var(--navigation-highlight);
    outline-offset: 2px;
}
__NAV__ [data-testid="stWidgetLabel"]::before,
__NAV__ label[data-baseweb="radio"]::before {
    content: "";
    flex: 0 0 var(--icon-width, 16px);
    height: var(--icon-width, 16px);
    background-color: currentColor;
    -webkit-mask: var(--navigation-icons) var(--icon-offset, 0px) center no-repeat;
    mask: var(--navigation-icons) var(--icon-offset, 0px) center no-repeat;
    -webkit-mask-size: var(--icon-sheet-width, 128px) var(--icon-width, 16px);
    mask-size: var(--icon-sheet-width, 128px) var(--icon-width, 16px);
}
__NAV__ label[data-baseweb="radio"]:nth-child(1) { --icon-offset: -16px; }
__NAV__ label[data-baseweb="radio"]:nth-child(2),
__NAV__ label[data-baseweb="radio"]:nth-child(8) { --icon-offset: -32px; }
__NAV__ label[data-baseweb="radio"]:nth-child(3) { --icon-offset: -48px; }
__NAV__ label[data-baseweb="radio"]:nth-child(4) { --icon-offset: -64px; }
__NAV__ label[data-baseweb="radio"]:nth-child(5) { --icon-offset: -80px; }
__NAV__ label[data-baseweb="radio"]:nth-child(6) { --icon-offset: -96px; }
__NAV__ label[data-baseweb="radio"]:nth-child(7) { --icon-offset: -112px; }
</style>
"""
    .replace("__NAV__", navigation_selector)
    .replace("__SPRITE__", navigation_icon_sprite)
    .replace("__ACTIVE__", str(active_navigation_item)),
    unsafe_allow_html=True,
)


if selected=='Abstract':
    st.title("Spotify Abstract")
    
    st.markdown("The dataset we will be using consists of information about thousands of tracks on Spotify. It contains several variables, including tracks by popular and unpopular artists, the artists of each track, the genres of each track, the labels under which the artists released the tracks, and musical attributes like danceability, valence, and energy. The target variable is the last variable, 'art_pop_level,' representing the popularity of the track’s artist, with the values “popular” and “unpopular”.")
    st.markdown("In this case study, we will analyze data of thousands of Spotify tracks available as of 2023. We will examine the patterns and correlations between each variable and the target variable 'art_pop_level' to determine which factors most likely influence the popularity of the artist. We will create a prediction model using the Naive Bayes algorithm to predict whether the artist is popular or unpopular based on selected variables (predictors) in the dataset.")
    
    st.markdown('<p style="font-size:14px"><i>Note: This app is best viewed in light mode, click on settings and then select "light"</i></p>',unsafe_allow_html=True)





if selected=="Background Information":
    st.title("Background Information")
    
    st.markdown("Spotify is currently one of the biggest music streaming platforms. As of 2023, Spotify has over 100 million tracks and more than 574 million users, including 226 million subscribers.<sup>1</sup> The dataset we’ll be examining contains tracks within the top 25 popular music genres (including pop, rock, hip hop, etc.).",unsafe_allow_html=True)
    
    st.markdown("Spotify for Artists, the platform that artists use, displays basic information about an artist’s track performance, including the number of streams, listeners, followers, top songs, etc. However, it does not account for key factors such as track attributes (danceability, valence, energy, etc.) and the popularity index of the tracks and artists themselves. Meanwhile, the Spotify algorithm uses these hidden indicators to recommend songs.<sup>2</sup>",unsafe_allow_html=True)
    st.markdown("SSpotify’s Popularity Index ranks an artist’s popularity relative to other artists on a scale from 0 to 100. While the Popularity Index is mainly determined by the recent number of streams, other factors (saves, shares, likes, playlists) can also influence it.<sup>3</sup> Since Spotify generates “popular tracks” based on the number of all-time and recent streams<sup>4</sup>, we can assume that track popularity can also influence an artist’s popularity.",unsafe_allow_html=True)
    st.markdown("According to previous studies by experts, the most common genre on Spotify (as of 2023) is pop, followed by hip-hop, but track popularity isn’t necessarily related to its musical genre, as there can be popular tracks across all genres. Genres like pop, hip-hop, and R&B can increase an artist’s chance of higher popularity and chart performance.<sup>5</sup> As of 2023, the top genres on Spotify are pop, EDM, rap, and rock<sup>6</sup>.",unsafe_allow_html=True)
    st.markdown("Though there are statements about popular artists today having high levels of danceability, energy, and valence, these do not guarantee artist popularity and success. While no definitive relationship is established between popularity and valence, more popular artists tend to have more energetic and danceable tracks. <sup>7</sup>", unsafe_allow_html=True)
    st.markdown("It is also said that artists under major labels can significantly outperform artists with indie labels in terms of overall popularity.<sup>8</sup> Due to the greater purchasing power of major labels, they can afford big advances, fancy packaging, and large promotional budgets, boosting an artist’s popularity upon an album or track’s release.<sup>9</sup> This case study also aims to test these claims to examine the factors most likely affecting artist popularity.",unsafe_allow_html=True)    




if selected=="Data Cleaning":
    st.title('Data Cleaning')
    st.markdown("The data cleaning process mainly involves cleaning music genres (organizing smaller subgenres into larger genre categories), cleaning artist labels (converting sublabels into major labels of which they are from), and adding a variable to measure the level of each musical attribute.")
    
    st.header('Genre Cleaning')
    
    st.markdown("As there are far too many subgenres in the dataset (pop rap, pop dance, west cost rap, etc.), I had to convert them into their main genres (such as pop, rock, hip hop, edm). Initially, all the music subgenres per track were stored in a list format, so I had to use the library 'literal_eval' and the 'pd.DataFrame.explode()' function to take all the subgenres out of the list format to organize and clean them.")
    st.markdown("By cleaning music genres, I have matched the specific subgenres in the dataset with their main genres using a dictionary 'genre_dict', with each key being the main genre and each value being the list of subgenres. Using the dictionary, I have replaced each of the subgenres that appear in the dataset as its corresponding main genre. This allows for broader categories when exploring Spotify tracks by music genres in the next section.")
    with st.expander("Click to view the genre cleaning code"):
        st.code('''# Use literal_eval to take all the genres out of the list format and stack them as a separate column
artist_genres_explode = spotify['artist_genres'].apply(literal_eval).explode()
# Then, rename the column as 'genres'
artist_genres_explode.rename('genres',inplace=True)
# Merge the spotify dataframe with the new genres column
spotify_merged = pd.merge(spotify,artist_genres_explode,left_index=True,right_index=True)

# Make the dictionary for all subgenres in the dataset to match their main genres
genre_dict = {'blues':['blues','blues rock','chicago blues','country blues','delta blues','desert blues','electric blues','jazz blues','modern blues','punk bluess','rhythm and blues','r&b','southern rock','texas blues'],
              'classical music':['renaissance','baroque','british contemporary classical','british modern classical','german baroque','classical','classical era','early modern classical','classical performance','early romantic era','english baroque','german romanticism','italian romanticism','late romantic era','impressionism','romantic','post-romantic era','contemporary classical','new romantic','neoclassicism','orchestral performance','violin','russian romanticism','opera','operetta','classical soprano','italian soprano','classical tenor','italian tenor','classical baritone'],
              'christian':['christian music','ccm','gospel','orthodox chant'],
              'choir':['british choir','cambridge choir','cathedral choir','choral',"children's choir",'south african choral','university choir'],
              'country':['alternative country','australian country','bluegrass','classic country pop','classic texas country','classic oklahoma country','contemporary country','country dawn','country pop','country rap','country road','country rock','modern country rock','nashville sound','outlaw country','progressive country','southern rock','texas country','western swing'],
              'cover':['classify','bardcore','fake','piano cover'],
              'dance':['arkansas country','edm','acid jazz','alternative dance','ballet','ballroom dance','boleros','bolero','cha-cha-cha','dance pop','dance punk','dance rock','dansband','disco','filmi','lounge','mambo','polka','pop dance','post-disco','uk dance','rumba','salsa','tango','twist','waltz'],
              'disco':['eurodisco','italo disco','nu disco','post-disco'],
              'early music':['early music','early music ensemble'],
              'edm':['breakbeat','drum and bass','dubstep','brostep','dance pop','dutch edm','electroclash','electronic trap','edm','freestyle','futurepop','grime','hardcore','hardstyle','electro house','house','big room','slap house','progressive house','jungle','moombahton','new beat','nu-disco','techno','trance'],
              'electronic':['ambient','compositional ambient','edm','dance pop','downtempo','dub','electronic rock','electro house','electropop','electropunk','folktronica','hyperpop','indietronica','industrial','metropopolis','new wave','noise','synth-pop','trip hop'],
              'experimental':['avant-garde','avant-pop','free improvisation','industrial','math rock','mellow gold','noise','neofolk','pov: indie','experimental pop','experimental rock'],
              'flamenco':['flamenco'],
              'folk':['ethnic','ectofolk','maritime','mariachi','music hall','norteno','folk-pop','folk pop','folk','folk rock','skiffle','sierreno','traditional','ranchera'],
              'funk':['acid jazz','funk','funk rock','g funk','go-go','jazz funk','p funk','synth funk','minneapolis sound'],
              'gospel':['gospel','gospel r&b','gospel soul','gospel rap'],
              'gothic':['cold wave','gothic country','dark wave','death rock','ethereal wave','gothabily','gothic metal','gothic rock'],
              'heavy metal':['alternative metal','avant-garde metal','birmingham metal','black metal','christian metal','death metal','djent','doom metal','extreme metal','folk metal','funk metal','glam metal','gothic metal','groove metal','heavy metal','industrial metal','melodic death metal','metal','metalcore','nu metal','proto-metal','power metal','progressive metal','rap metal','sludge metal','speed metal','stoner rock','symphonic metal','thrash metal','viking metal'],
              'hip hop':['rap','alternative hip hop','atl hip hop','atl trap','cali rap','canadian hip hop','chicago rap','comedy hip hop','conscious hip hop','country rap','crunk','detroit hip hop','dirty rap','dirty south rap','drill','east coast hip hop','electro','emo rap','experimental hip hop','gangster rap','g funk','gangsta rap','grime','hardcore hip hop','hip house','hip pop','houston rap','igbo rap','jazz rap','jewish hip hop','kwaito','trap latino','latin hip hop','lo-fi','lo-fi product','memphis hip hop','melodic rap','metropopolis','nerdcore','new jack swing','old school atlanta hip hop','otacore','philly rap','pittsburgh rap','progressive rap','psychedelic rap','queens hip hop','southern hip hop','rap metal','rap rock','trap','trap queen','underground hip hop','west coast rap','west coast trap'],
              'instrumental':['bardcore','instrumental','karaoke','piano cover'],
              'jazz':['adult standards','avant-garde jazz','bebop','cool jazz','contemporary post-bop','dixieland','easy listening','exotica','free jazz','gothic','lounge','jazz','jazz blues','jazz funk','jazz fusion','jazz rock','jazz piano','jazz saxophone','latin jazz','nu jazz','smooth jazz','soul jazz','spiritual jazz','swing','vocal jazz','quiet storm'],
              'new age':['celtic','meditation','new age','new age piano'],
              "children's music":["children's music","preschool children's music",'lullaby','nursery','musica para ninos'],
              'opera':['opera','operetta','classical soprano','italian soprano','classical tenor','italian tenor','classical baritone'],
              'pop':['alternative pop','antiviral pop','art pop','antiviral pop','baroque pop','barbadian pop','bow pop','britpop','c-pop','canadian pop','chamber pop','chalga','classic country pop','classic opm','country pop','chillwave','dance pop','dream pop','electroclash','electropop','europop','experimental pop','french pop','folk pop','folk-pop','futurepop','hip pop','hyperpop','indian pop','indie pop','new wave pop','k-pop','k-pop boy group','latin pop','latin arena pop','urbano latino','metropopolis','mexican pop','new orleans rap','noise pop','pop dance','pop punk','pop rock','pop rap','pop r&b','power pop','progressive pop','post-teen pop','shibuya-kei','sophisti-pop','spanish pop','sunshine pop','swamp pop','synth-pop','minneapolis sound','taiwanese pop','teen pop','uk pop','quiet storm','viral pop'],
              'reggae':['dancehall','reggae','reggae fusion','roots reggae','lovers rock','ragga','reggae rock','reggaeton'],
              'rhythm and blues':['rhythm and blues','r&b','alternative r&b','contemporary r&b','canadian contemporary r&b','funk','soul','boogie','doo-wop','pop r&b','urban contemporary','quiet storm'],
              'rock':['album rock','alternative rock','british invasion','classic rock','christian rock','christian alternative rock','heartland rock','heavy metal','indie rock','irish rock','modern rock','modern country rock','rock-and-roll','punk rock','acid rock','alternative rock','arena rock','art rock','avant-prog','baroque pop','blues rock','britpop','celtic rock','country rock','comedy rock','dance rock','death rock','desert blues','electronic rock','experimental rock','folk rock','funk rock','minneapolis sound','garage rock','glam rock','gothabilly','gothic rock','grunge','hard rock','latin rock','metal','instrumental rock','jazz rock','k-pop girl group','latin alternative','mellow gold','neo-progressive rock','new wave','noise rock','permanent wave','proto-metal','pop rock','post-grunge','post-punk','post-rock','pov: indie','power pop','progressive country','progressive rock','proto-punk','psychedelic rock','pub rock','punk','rap rock','reggae rock','rockabilly','rock en espanol','soft rock','southern rock','space rock','surf music','surf rock','swamp rock','symphonic rock','synth rock','yacht rock'],
              'samba':['bossa nova','pagode'],
              'sound':['environmental','sleep','sound','water'],
              'singer-songwriter':['singer-songwriter'],
              'soundtrack':['soundtrack','theme','british soundtrack','orchestral soundtrack','anime', 'anime score', 'japanese classical', 'japanese soundtrack', 'orchestral soundtrack','japanese vgm','japanese celtic'],
              'soul':['blue-eyed soul','british soul','classic soul','motown','neo soul','pop soul','northern soul','southern soul','progressive soul','psychedelic soul','soca','soul jazz','quiet storm'],
              'workout product':['workout product'],
              'world music':['banda','boleros','bolero','calypso','cha-cha-cha','classic opm','conga','cuban','dance hall','dub','exotica','gamelan','kulintang','igbo highlife','mamob','mariachi','musica mexicana','musica sonorense','norteno','old school dancehall','rocksteady','rumba','salsa','sierreno','reggae','ranchera','ska','traditional','tropical','urbano latino','worldbeat','zouk']
              }

# Replace each subgenre name as their main genre
spotify_merged['genres'].replace({subgenre:genre for genre,subgenres in genre_dict.items() for subgenre in subgenres},inplace=True)''',language='python')
    
    st.markdown("Afterwards, I have extracted the part of dataframe containing the top 25 most appeared genres in the dataset. I have created a frequency table of each element in the genre column, extracted the top 25 most frequently occurred genres, and sliced the rows of the dataframe where any of the top 25 genres are present in the genre column.")
    
    with st.expander("Click to view the code to slice the top 25 genres"):
        st.code('''# Generate the frequency table of genres
genre_count = spotify_merged['genres'].value_counts()
top_25 = pd.DataFrame(genre_count[:25])
# Extract the names of the top 25 genres, stored as the frequency table's index
top_25_genres = top_25.index

# Create a function that determine if a genre is in 'top_25_genres'
def in_top_25(element):
    if element in top_25_genres:
        return True
    else:
        return False

# Use the function to slice the Spotify dataframe & make the top 25 genre data
top_25_column = spotify_merged['genres'].apply(in_top_25)
top_25_genre_data = spotify_merged[top_25_column]
#Finally, save the Spotify dataframe as a copy of top_25_genre_data
spotify = top_25_genre_data.copy()''',language='python')
    
    st.markdown("The first 100 rows show the original and cleaned genre columns.")
    st.dataframe(spotify.head(preview_rows)[['artist_genres', 'genres']])

    
    st.header('Label Cleaning')
    
    st.markdown('Cleaning the music labels involves a more complicated process than cleaning genres. The steps mainly involve manually research the main labels (Sony, Warner, Universal, or independent) that each specific labels are under, web scraping label names, and updating labels by their initial characters (10:22pm, 10k, etc.).')
    st.markdown("Similar to cleaning genres, I have researched the top sublabels in the dataset, organized them into their main labels, and made a new column 'main_label' that converts the sublabels into their main labels.")
    
    with st.expander("Click to view the label cleaning code"):
        st.code('''# Create the lists of sublabels per each main label
sony_subs = ['Sony Music','Sony Classical','Sony Music Latin','Columbia','Columbia Records','Columbia/Legacy','Columbia Nashville Legacy','RCA Records','RCA Records Label','Arista','Arista Records','Arista/Legacy','Epic','Epic/Legacy','Epic/Freebandz','Epic/Freebandz/A1','Jive','RCA/Legacy','RCA','Legacy','Legacy Recordings']
warner_subs = ['Warner Records','Warner Classics','Warner Classics International','300 Entertainment','Atlantic Records','Asylum','Big Beat','Nonesuch','Maverick','Sire','Reprise','Parlophone','Chrysalis','EMI','Harvest','Parlophone (France)','Parlophone UK','Regal','Rhino','Rhino/Warner Records','Roadrunner Records','TK','Roulette','Bearsville','Del-Fi','Atco','Elektra Records','Rhino/Elektra','Naxos','earMUSIC','Generation Now/Atlantic','Priority Records']
universal_subs = ['CM/Republic','Geffen*','Ultra Records, LLC','CAPITOL CATALOG MKT (C92)','eOne Music','Rhino Atlantic','Mercury Studios','Young Money Records, Inc.','Universal-Island Records Ltd.','MCA Nashville','Universal Music, a division of Universal International Music BV','Big Machine Records, LLC','300 Entertainment/Atl','Deutsche Grammophon (DG)','Interscope','Interscope Records','Geffen','Geffen Records','UNI/MOTOWN','MOTOWN','Motown','A&M','Aftermath','CM/Republic','CM','Capitol','Capitol Records','Decca Music Group Ltd.','Def Jam Recordings','Republic','Republic Records','Island Records','Polydor Records','Verve Reissues','UMC (Universal Music Catalogue)','SM Entertainment (often distributed by various majors including Universal)','Musical Freedom','Universal Records','Cash Money Records/Young Money Ent./Universal Rec.','WM Mexico','Universal Music Spain S.L.','Nicki Minaj/Cash Money','Universal Music Mexico','UME - Global Clearing House','Taylor Swift']

# Create the dictionary of labels, with the main label as the key, and the list of sublabels as its values
label_dict = {'Sony':sony_subs, 'Warner':warner_subs, 'Universal':universal_subs}
# Replace each sublabel name as their main label 
spotify.loc[:,'main_label'] = spotify['label'].replace({sub_label:label for label,sub_labels in label_dict.items() for sub_label in sub_labels})''',language='python')
    
    st.markdown("Afterwards, I have used Python's request and BeautifulSoup libraries to scrape all the label names, from the Wikipedia pages about the list of Sony, Warner and Universal music labels. Each label name is displayed as the titles of each list element <li>. For example, here is how I scraped the sublabel names from the Sony Labels page:")
    with st.expander("Click to view the web scraping code"):
        st.code('''# URL of the Wikipedia page
sony_url = "https://en.wikipedia.org/wiki/List_of_Sony_Music_labels"

# Fetch the content of the page
response = requests.get(sony_url)

content = response.content

# Parse the content with BeautifulSoup
soup = BeautifulSoup(content, 'html.parser')

all_ul = soup.find_all('ul')

sony_titles = []

for ul in all_ul:
    # Find all li elements within each ul
    li_elements = ul.find_all('li')
    for li in li_elements:
        # Check if li contains an a tag
        a_tag = li.find('a')
        if a_tag:
            # Extract the title attribute if it exists
            title = a_tag.get('title')
            if title:
                sony_titles.append(title)
        else:
            # Extract the text content of the li element
            text = li.get_text(strip=True)
            sony_titles.append(text)''', language='python')
    
    
    st.markdown("As there are still many scraped sublabels that are unmatched with the sublabels in the DataFrame, I had to create a function 'update_labels' that updates the 'clean_labels' dictionary, which its key is the sublabel and its value is the main label. Then, I implemented a loop that uses the function to convert the label names into their main label based on the first 3-7 characters (like 10:22pm, 10k, 143, atlantic)")
    with st.expander("Click to view the update label function and loop"):
        st.code(r"""clean_labels = {}

def update_labels(label, string, inplace=False):
    '''
    Use the first 3-7 characters as the input string, to match all instances of the corresponding
    label name with the scraped sublabels that are not yet matched with what's in the dataframe; 
    then, update the clean_label dictionary with the key as the matched label and the value as its main 
    label
    '''
    temp_data_labels = data_labels.str.replace('\(', ' ').str.replace('\)', ' ')
    results = temp_data_labels[temp_data_labels.str.contains(string)]
    main_label = all_scraped_labels_dict[label]
    dict_results = {k:main_label for k in results}
    if inplace:
        clean_labels.update(dict_results)
    if len(results) == 0:
        return dict_results, label
    return dict_results, None

still_unmatched_scraped = []

# Iterate through the rest of unmatched sublabels that are web-scraped
for label in unmatched_scraped_labels[1:]:
    '''
    First, replace the paranthesis characters as it will generate an error when the first 3-7
    characters included an open paranthesis without a closing one; Afterwards, use a loop to extract the 
    string with first 3-7 characters and convert label names into their main label using the string
    '''
    temp_label = label.replace('(', ' ')
    temp_label = temp_label.replace(')', ' ')
    for i in range (3,8):
        match_dict, match_label = update_labels(label, temp_label[:i], inplace=True)
        if match_label is not None:
            still_unmatched_scraped.append([match_label, temp_label])""", language='python')
    
    st.markdown("The first 100 rows show the original and cleaned label columns.")
    st.dataframe(spotify.head(preview_rows)[['label', 'main_label']])
    
    
    
    st.markdown("Each of the musical features (danceability, valence, energy, etc.) needs to be converted to a level variable and assigned to a column. I have set the 'High' level to above or equal to 0.7 (70%), 'Decent' level to 0.5-0.7 (50-70%), and 'Low' level to below 0.5 (50%). I have defined a function in order to do this:")
    func_code = '''def label(element):
    if element >= 0.7:
        return 'High'
    elif element >= 0.5:
        return 'Decent'
    elif element < 0.5:
        return 'Low'
    else:
        return 'Unknown' '''
    st.code(func_code,language='python')
    
    st.markdown("Then the function is applied on each of the musical attribute columns to create new columns for each. For example, the following line shows that the function is applied on the danceability column, to create a 'danceability_level' column to organize the high to low danceability levels:")
    apply_code = '''spotify.loc[:,'danceability_level'] = spotify['danceability'].map(label)'''
    st.code(apply_code,language='python')
    
    
    st.markdown("There are some columns in the dataset, like 'mode' and 'key', their elements are represented as numbers instead of words (such as in 'mode', 'major' is represented as 1, 'minor' is represented as 0). This will create confusions when analyzing the data, so we have to replace the numbers with their corresponding verbal meanings. To do so, we have to convert these variables from numeric to string format, create a dictionary of replacement values, and apply the dictionary to replace values for the variables.")
    replace_code = '''key_dict = {'0.0':'C','1.0':'C#/Db','2.0':'D','3.0':'Eb','4.0':'E','5.0':'F','6.0':'F#/Gb','7.0':'G','8.0':'G#/Ab','9.0':'A','10.0':'Bb','11.0':'B'}
spotify.loc[:,'key'] = spotify['key'].astype(str)
spotify.loc[:,'key'] = spotify.loc[:,'key'].replace(key_dict)
spotify.loc[:,'mode'] = spotify.loc[:,'mode'].astype(str).replace({'1.0':'Major','0.0':'Minor'})'''
    st.code(replace_code,language='python')
    
    
    st.markdown("Finally, here is part of the cleaned dataset (since the original dataset is really large, the last 50 rows are displayed instead):")
    st.dataframe(spotify.tail(50))



if selected=="Exploratory Analysis":
    st.title('Exploratory Analysis')
    st.markdown("In this section, we will explore the types of variables (numeric & categorical) of our dataset, and how those variables influence artist popularity. By visualizing data using various types of graph (scatter, box plot, histogram, etc.), we can have a clear idea of how each variable relates to the overall artist popularity. You are free to choose any variable(s) and display the graph to see how much it relates to artist popularity.")
    
    col3,col4=st.columns([3,5])
    col3.markdown(" ")
    
    col3.header("Box Plot: Numeric Variables vs. Artist Popularity Level")
    
    with st.form("Box plot"):
        y_select = col3.selectbox("Select one numeric variable", num_dict.values(),key=2)
        y_select_new = [k for k,v in num_dict.items() if v == y_select][0]
        submitted=st.form_submit_button("Submit to produce the box plot")
        if submitted:
            fig = popularity_box_plots([y_select_new], [y_select], 650, 440)
            fig.update_layout(title=f"Artist popularity level vs. {y_select}")
            fig.update_traces(marker_line_width=1)
            fig.update_xaxes(title_text="<b>Artist Popularity Level</b>", title_font_size=14)
            fig.update_yaxes(title_text=f"<b>{y_select}</b>", title_font_size=14)
            fig.update_layout(title_x=0.2, legend_title_font_size=14, legend_title_text="<b>Artist Popularity Level</b>", legend_bordercolor="green", legend_borderwidth=2, hoverlabel_font_size=14)
            fig.for_each_annotation(lambda a: a.update(text=f'<b>{a.text.split("=")[-1]}</b>',font_size=14))
            col4.plotly_chart(fig)
    
    
    col1,col2=st.columns([3,5])
    col1.markdown(" ")
    
    col1.header("Histogram: Distribution of Numeric Variables")
    
    with st.form("Histogram"):
        x_select = col1.selectbox("Select one numeric variable",num_dict.values(),key=1)
        x_select_new = [k for k,v in num_dict.items() if v == x_select][0]
        check1 = col1.checkbox("Specify the number of bins",key=88)
        check2 = col1.checkbox("Normalized histogram",key=66)
        n = 10
        percent = None
        percent_text = 'Count'
        if check1:
            n = col1.number_input('Insert a number', min_value=10, max_value=500, step=10)
        if check2:
            percent = 'percent'
            percent_text = 'Percent (%)'
        submitted=st.form_submit_button("Submit to produce the histogram")
        if submitted:
            edges = np.histogram_bin_edges(spotify[x_select_new].dropna(), bins=int(n))
            centers = (edges[1:] + edges[:-1]) / 2
            fig = go.Figure()
            for level, color in zip(popularity_levels, color_list):
                values = spotify.loc[spotify['art_pop_level'].eq(level), x_select_new].dropna()
                counts = np.histogram(values, bins=edges)[0]
                if percent and len(values):
                    counts = 100 * counts / len(values)
                fig.add_bar(x=centers, y=counts, name=level, marker_color=color)
            fig.update_layout(barmode='group', title=f"Artist popularity level vs. {x_select}")
            fig.update_traces(marker_line_width=1)
            fig.update_xaxes(title_text=f"<b>{x_select}</b>", title_font_size=14)
            fig.update_yaxes(title_text=f"<b>{percent_text}</b>", title_font_size=14)
            fig.update_layout(title_x=0.2, legend_title_font_size=14, legend_title_text="<b>Artist Popularity Level</b>", legend_bordercolor="green", legend_borderwidth=2, hoverlabel_font_size=14)
            fig.for_each_annotation(lambda a: a.update(text=f'<b>{a.text.split("=")[-1]}</b>',font_size=14))
            col2.plotly_chart(fig)
    
    
    col7,col8=st.columns([3,5])
    col7.markdown(" ")
    
    col7.header("Bar Chart: Distribution of Categorical Variables")
    
    with st.form("Bar"):
        x_select = col7.selectbox("Select one category variable",cat_dict.values(),key=5)
        x_select_new = [k for k,v in cat_dict.items() if v == x_select][0]
        check = col7.checkbox("Normalized bar chart",key=68)
        percent = None
        percent_text = 'Count'
        if check:
            percent = 'percent'
            percent_text = 'Percent (%)'
        submitted=st.form_submit_button("Submit to produce the bar chart")
        if submitted:
            counts = pd.crosstab(
                spotify[x_select_new], spotify['art_pop_level'],
                normalize='columns' if percent else False,
            )
            fig = go.Figure()
            for level, color in zip(popularity_levels, color_list):
                values = counts[level] * 100 if percent else counts[level]
                fig.add_bar(x=counts.index, y=values, name=level, marker_color=color)
            fig.update_layout(barmode='group', title=f"Artist popularity level vs. {x_select}")
            fig.update_traces(marker_line_width=1)
            fig.update_xaxes(title_text=f"<b>{x_select}</b>", title_font_size=14)
            fig.update_yaxes(title_text=f"<b>{percent_text}</b>", title_font_size=14)
            fig.update_xaxes(categoryorder='total descending')
            fig.update_layout(title_x=0.2, legend_title_font_size=14, legend_title_text="<b>Artist Popularity Level</b>", legend_bordercolor="green", legend_borderwidth=2, hoverlabel_font_size=14)
            fig.for_each_annotation(lambda a: a.update(text=f'<b>{a.text.split("=")[-1]}</b>',font_size=14))
            col8.plotly_chart(fig)
    
    
    col9,col10=st.columns([3,5])
    col9.header("Scatter Plot: Numerical Variables Comparison")
    
    with st.form("Scatter"):
        x_select = col9.selectbox("select one variable for the x-axis", num_dict.values(), key=43)
        x_select_new = [k for k,v in num_dict.items() if v == x_select][0]
        y_select = col9.selectbox("select one variable for the y-axis", np.setdiff1d(list(num_dict.values()), x_select), key=44)
        y_select_new = [k for k,v in num_dict.items() if v == y_select][0]
        submitted=st.form_submit_button("Submit to produce the scatterplot")
        if submitted:
            plotted = spotify[[x_select_new, y_select_new, 'art_pop_level']].dropna()
            if len(plotted) > 20_000:
                plotted = plotted.sample(n=20_000, random_state=2023)
            fig = px.scatter(plotted, x=x_select_new, y=y_select_new, color='art_pop_level', color_discrete_sequence=color_list, labels=all_cols_dict, title=f"{x_select} vs. {y_select}")
            fig.update_traces(marker_line_width=1)
            fig.update_xaxes(title_text=f"<b>{x_select}</b>", title_font_size=16)
            fig.update_yaxes(title_text=f"<b>{y_select}</b>", title_font_size=16)
            fig.update_layout(title_x=0.3, legend_title_font_size=14, legend_title_text="<b>Artist Popularity Level</b>", legend_bordercolor="green", legend_borderwidth=2, hoverlabel_font_size=14)
            col10.plotly_chart(fig)
            col10.caption(f"Scatter plot shows {len(plotted):,} records.")
    
    
    col11,col12=st.columns([3,5])
    col11.header("KDE (Kernel Density Estimation) Graph: Probability Density Based on Different Categories")
    
    with st.form("KDE"):
        num_select = col11.selectbox("Select one numeric variable",num_dict.values(), key=130)
        num_select_new = [k for k,v in num_dict.items() if v == num_select][0]
        cat_select = col11.selectbox("Select one category variable",cat_dict.values(), key=131)
        cat_select_new = [k for k,v in cat_dict.items() if v == cat_select][0]
        specific_category = col11.selectbox("Select a specific category", sorted(spotify[cat_select_new].unique()), key=132)
        submitted=st.form_submit_button("Submit to produce the KDE graph")
        if submitted:
            fig4 = go.Figure()
            category_rows = spotify[cat_select_new].eq(specific_category)
            for level, color in zip(popularity_levels, color_list):
                values = spotify.loc[category_rows & spotify['art_pop_level'].eq(level), num_select_new].dropna()
                if len(values) < 2 or values.min() == values.max():
                    col12.caption(f"{level} has too little variation for a density curve.")
                    continue
                grid = np.linspace(values.min(), values.max(), 200)
                density = stats.gaussian_kde(values)(grid)
                fig4.add_scatter(x=grid, y=density, mode='lines', name=level, line_color=color)
                fig4.add_vline(values.mean(), line_color=color)
            fig4.update_yaxes(title_text='<b>Density</b>')
            fig4.update_xaxes(title_text=f'<b>{num_select}</b>')
            fig4.update_layout(width=800, height=500, title_text=f"<b>Kernel Density of {num_select} in {specific_category} {cat_select} with their respective means</b>")
            col12.plotly_chart(fig4)
            col12.markdown(f"Note: the vertical line across the graph indicates the mean of {num_select} in {specific_category} {cat_select}.")
    
    
    
    col13,col14=st.columns([3,5])
    
    col13.header("Sunburst graph: Numeric Variables vs. Genres, Main Label & Artist Popularity Level")
    
    with st.form("Sunburst"):
        value_select = col13.selectbox("Select one numeric variable", num_dict.values(), key=26)
        value_select_new = [k for k,v in num_dict.items() if v == value_select][0]
        path_order = ['art_pop_level','genres','main_label']
        check = col13.checkbox("Check to view label before genre",key=100)
        if check:
            path_order = ['art_pop_level','main_label','genres']
        color_radio = col13.radio("Choose the feature to base the color on",['genres','art_pop_level','main_label'],key=107)
        submitted=st.form_submit_button("Submit to produce the graph")
        if submitted:
            totals = spotify.groupby(path_order, as_index=False, observed=True)[value_select_new].sum()
            fig = px.sunburst(totals, path=path_order, values=value_select_new, color=color_radio, color_discrete_sequence=color_list, labels=all_cols_dict, title=f"{value_select} vs. Genres, Main Label & Artist Popularity Level")
            fig.update_traces(textinfo="label+percent parent")
            fig.update_layout(width=600, height=600)
            col14.plotly_chart(fig)
    
    
    
    col5,col6=st.columns([3,5])
    col5.header("Chi-Square")
    col5.markdown("To determine the statistical relationship between two categorical variables, a Chi-square test of independence can be implemented to check whether the two variables are likely related or independent to each other. A larger Chi-square statistic indicates a stronger relation between the two variables, while a smaller Chi-square statistic indicates that they're more likely independent (i.e., weaker relation between them). We will generate a bar plot that shows each selected target variable versus their Chi-square statistics, to see which ones are more strongly related to the selected target variable.")
    
    predictors = st.multiselect("Select predictor variables", cat_dict.values(), key=20, default=None)
    predictors_new = [k for k,v in cat_dict.items() if v in predictors]
    target = st.selectbox("Select Target Variable", np.setdiff1d(list(cat_dict.values()), predictors), key=23)
    target_new = [k for k,v in cat_dict.items() if v == target][0]
    check_log = st.checkbox("Display log scale")
    logy = False
    if check_log:
        logy = True
    submitted=st.button("Submit to generate the graph")
    if submitted:
        chi_explore = [[i] + list(stats.chi2_contingency(pd.crosstab(spotify[i],spotify[target_new]))[0:2]) for i in predictors_new]
        chi_data = pd.DataFrame(chi_explore, columns=['Predictor','Chi-Square Statistic','P-Value'])
        chi_data['Predictor'] = chi_data['Predictor'].replace({k:v for k,v in cat_dict.items()})
        fig = px.bar(chi_data, x='Predictor', y='Chi-Square Statistic', hover_name='Predictor', hover_data='P-Value', color='Predictor', title=f'<b> Chi-Square Value of Predictor Variables and {target}</b>',log_y=logy)
        fig.update_xaxes(categoryorder='total descending')
        col6.plotly_chart(fig)






if selected == "Testing Naive Bayes Predictions":
    st.title("Interactive Naive Bayes Predictions")
    with st.form("Naive Bayes"):
        predictors = st.multiselect("Select multiple variables that you want to include to predict artist popularity", np.setdiff1d(list(num_dict.values())+list(cat_dict.values()), ['Artist Popularity','Artist Popularity Level']), key=20, default=None)
        predictors_new = [k for k,v in num_dict.items() if v in predictors]
        predictors_new += [k for k,v in cat_dict.items() if v in predictors]
        submitted = st.form_submit_button("Submit to view predictions and accuracy")
        if submitted:
            if predictors_new:
                show_prediction_preview(st, predictors_new)
            else:
                st.warning("Select at least one predictor.")
    st.markdown("Click to view the following code being implemented for my Naive Bayes Classifier if you're interested to understand how it works!")
    with st.expander("View the function"):
        st.code(getsource(naive_bayes), language='python')
    

if selected == "Data Analysis":
    st.title("Data Analysis")
    st.markdown('')
    st.markdown("Now we will identify the factors that will most likely affect artist popularity, by the process of selecting effective predictors for the Naive Bayes model to make the most accurate predictions. Accuracy is crucial to evaluate the Naive Bayes model's performance, and a good prediction model needs a benchmark percentage of accuracy to be evaluated against. In our dataset, the most frequent category of artist popularity level is 'Popular', which takes up 74.57% of the whole data. Hence, a good model must have an accuracy higher than that.")
    st.write(spotify['art_pop_level'].value_counts(normalize=True))
    
    
    st.header("Naive Bayes Accuracy for All Variables")
    col1,col2=st.columns([3,5])
    col1.markdown("First, I have used all the variables as the predictors to my Naive Bayes model. This results in an 81% accuracy, which is ideal as it is higher than the baseline accuracy of 74.57%.")
    col1.markdown("However, in the analysis, more effective predictors should be selected for my model to improve its overall accuracy. If we include the most correlated variables with the target variable (artist popularity level) as the predictors, then it may result in an overall better accuracy.")
    show_prediction_preview(col2, np.setdiff1d(spotify.columns,'art_pop_level'))
    
    
    st.header("Selecting Category Variables as Predictors")
    st.subheader("Chi-square test")
    
    col3,col4=st.columns([4,5])
    col3.markdown("From the exploratory section, we know that the chi-square test of independence can be used to test whether a variable is independent or correlated with the target variable, artist popularity level. On the right is the DataFrame containing the chi-square statistic and the p-value of each variable, which are the results of the chi-square test.")
    col3.markdown("We can also visualize the chi-square results using bar plot. The higher the chi-squared statistic of a variable, the more likely the variable is closely related with the target variable.")
    
    predictors = np.setdiff1d(list(cat_dict.values()),'Artist Popularity Level')
    predictors_new = [k for k,v in cat_dict.items() if v in predictors]
    target = 'art_pop_level'
    chi_explore = [[i] + list(stats.chi2_contingency(pd.crosstab(spotify[i],spotify[target]))[0:2]) for i in predictors_new]
    chi_data = pd.DataFrame(chi_explore, columns=['Predictor','Chi-Square Statistic','P-Value'])
    chi_data['Predictor'] = chi_data['Predictor'].replace({k:v for k,v in cat_dict.items()})
    chi_data.sort_values('Chi-Square Statistic', ascending=False, ignore_index=True, inplace=True)
    col4.write(chi_data)
    
    col5,col6,col7=st.columns([4,5,6])
    
    col5.markdown('')
    col5.markdown('')
    col5.markdown("From the bar plot, we can clearly see that 'Main Artist' has the highest chi-squared value, followed by 'Genres'. It is more than obvious that if the artists themselves are popular, then the popularity level is of course 'Popular', and vice versa. The artist genres may also be strongly related to artist popularity, especially the popular ones like pop, hip hop, R&B and EDM, as mentioned in previous studies by experts.")
    
    fig = px.bar(chi_data, x='Predictor', y='Chi-Square Statistic', hover_name='Predictor', hover_data='P-Value', color='Predictor', title='<b> Chi-Square Values of Categorical Variables</b>')
    fig.update_layout(title_x=0.5, title_xanchor='center')
    col6.plotly_chart(fig)
    
    st.subheader("Testing the 'most correlated' categorical variables I")
    
    col8,col9=st.columns([4,4])
    
    col8.markdown("However, when both the Main Artist and Genres variables are tested against the model, it results in a low accuracy of 10.67%! This is likely because that the main artist column, 'artist_0', has far too much unique values in the dataset. Since the artist themselves are popular/unpopular already, we will drop this variable and do a chi-square test again.")
    
    show_prediction_preview(col9, ['artist_0','genres'])
    
    
    st.markdown("This time, we will display a log scale on the bar plot, so that the variables with lower chi-squared statistic (less correlated with the target variable) can be seen clearer.")
    predictors = np.setdiff1d(list(cat_dict.values()),['Main Artist', 'Artist Popularity Level'])
    predictors_new = [k for k,v in cat_dict.items() if v in predictors]
    target = 'art_pop_level'
    chi_explore = [[i] + list(stats.chi2_contingency(pd.crosstab(spotify[i],spotify[target]))[0:2]) for i in predictors_new]
    chi_data = pd.DataFrame(chi_explore, columns=['Predictor','Chi-Square Statistic','P-Value'])
    chi_data['Predictor'] = chi_data['Predictor'].replace({k:v for k,v in cat_dict.items()})
    fig = px.bar(chi_data, x='Predictor', y='Chi-Square Statistic', hover_name='Predictor', hover_data='P-Value', color='Predictor', log_y=True, title='<b> Chi-Square Values of Categorical Variables</b>')
    fig.update_layout(title_x=0.5, title_xanchor='center')
    fig.update_xaxes(categoryorder='total descending')
    st.plotly_chart(fig)
    
    st.subheader("Heatmap for correlation between categorical variables")
    
    st.markdown("We have seen that Genres are most relevant to artist popularity level, followed by Level of Energy. To determine the other predictors, we will make a heatmap of correlation between the categorical variables.")
    
    col10,col11=st.columns([4,5])
    col10.markdown("")
    col10.markdown("")
    col10.markdown("")
    
    col10.markdown("The heatmap shows the correlation between each categorical variable in our dataset,in terms of chi-squared values, with a color scale representing the correlation strength between each two vatiables. Yellow indicates a high correlation, green indicates a medium correlation, while cyan indicates a low correlation. Since the Naive Bayes algorithm assumes that all predictor variables are independent, the variables that are strongly related cannot be used as predictors together, such as Acousticness and Energy, or Acousticness and Danceability.")
    col10.markdown("We had Genres and Level of Energy as two of our categorical predictors based on the chi-squared graph. To find other effective predictors, we will examine the ones that are not highly correlated (have dark blue colors) with those two variables.")
    col10.markdown("From the graph, we have found that Main Label and Month of Release are the ones with low correlations with (highly independent towards) both Genres and Level of Energy. We will test the two variables one by one using the Naive Bayes function.")
    
    spotify_chi2 = pd.read_csv(data_dir / 'spotify_chi2.csv', index_col=0)
    spotify_chi2.index.name = None
    fig = px.imshow(spotify_chi2, color_continuous_scale=px.colors.sequential.Aggrnyl, text_auto=True, width=900, height=900, labels=all_cols_dict, range_color=[0,300000], title="<b>Correlation of Each Categorical Variable")
    fig.update_traces()
    fig.update_layout(title_x=0.5, title_xanchor='center')
    col11.write(fig)
    
    
    st.subheader("Testing the 'most correlated' categorical variables II")
    
    col15,col16,col17=st.columns([4,4,6])
    
    col15.markdown("Here, we see that Main Label can generate output with a bit higher accuracy than Month of Release, when tested together with Genres and Level of Energy. This shows that the artist's label can also influence artist popularity, as artists under major labels (Sony, Warner, Universal) are more likely to be popular than independent labels, as mentioned in previous studies by experts.")
    
    col16.markdown("Results with Month of Release")
    show_prediction_preview(col16, ['genres','energy_level','release_month'])
    col17.markdown("Results with Main Label")
    show_prediction_preview(col17, ['genres','energy_level','main_label'])
    
    st.markdown("")
    st.markdown("Therefore, our final categorical predictors will be Genres, Main Label and Level of Energy.")
    
    
    st.header("Selecting Numeric Variables as Predictors")
    st.subheader("Facet box plots")
    
    st.markdown("Facet plots are useful to directly see the difference in correlations between each variable against the target variable. In this case, we will use box plots as it shows the mean, upper quartile and lower quartile of each variable per category, to compare how much the overall influence each variable has on the target variable.")
    st.markdown("Due to having a huge dataset with a lot of numeric variables, it will be hard to process the graph with all variables in a huge dataset, so I only selected the variables that have significant correlations between it and artist popularity level.")
    

    correlated_columns = [numeric_columns_by_title[title] for title in highly_correlated]
    fig_1 = popularity_box_plots(correlated_columns, highly_correlated, 800, 800)
    fig_1.update_yaxes(matches=None,title='',showticklabels=True)
    fig_1.update_xaxes(showticklabels=False,title_text='')
    fig_1.add_annotation(x=-0.05,y=0.4,text="<b>Value of Each Variable</b>", textangle=-90, xref="paper", yref="paper",font_size=14)
    st.plotly_chart(fig_1)
    
    
    st.subheader("Testing the 'most correlated' numeric variables I")
    
    col18,col19=st.columns([4,4])
    
    col18.markdown("We have found that for all the variables above, the popular artists generally have greater mean & quartiles than unpopular artists, indicating a significant correlation. As a result, we have a 92.17% accuracy, even higher than the accuracy with the category variables!")
    col18.markdown("However, if we select carefully the specific predictors, then we are likely to generate an even higher accuracy that optimizes the model's performance.")
    
    show_prediction_preview(col19, ['danceability', 'energy', 'liveness', 'album_popularity', 'followers', 'track_popularity'])
    
    
    st.subheader("Heatmap for correlation between numerical variables")
    
    col20,col21,col22=st.columns([4,5,6])
    col20.markdown("")
    col20.markdown("")
    col20.markdown("")
    
    col20.markdown("Now we have another heatmap for the numerical variables, to measure the strength of correlations between each two variables using the correlation coefficient. In this case, the correlation coefficient is between -1 and 1, where a positive number indicates a positive correlation, and a negative number indicates a negative correlation.")
    col20.markdown("From the graphs above, we saw that Album Popularity, Number of Followers and Track Popularity (which are all popularity factors) have a significant impact on artist popularity, that popular artists obviously have popular albums & tracks, as well as greater number of followers, than unpopular artists. From the heatmap, we will find the variables that are more 'independent' and less correlated to these three variables to be used as predictors.")
    col20.markdown("We see that Danceability and Liveness has the overall least correlation with the popularity variables, so we will test the two variables one by one again, using the Naive Bayes function.")
    
    corr_df = spotify[correlated_columns].corr().round(4).rename(
        index=all_dict, columns=all_dict,
    )
    fig = px.imshow(corr_df, color_continuous_scale=px.colors.sequential.Aggrnyl, text_auto=True, width=900, height=900, title="<b>Correlation of Each Numeric Variable")
    fig.update_traces()
    fig.update_layout(title_x=0.5, title_xanchor='center')
    col21.plotly_chart(fig)
    
    
    st.subheader("Testing the 'most correlated' numeric variables II")
    
    col22,col23,col24=st.columns([4,4,6])
    
    col22.markdown("Here, we see that Danceability can generate output with a bit higher accuracy than Liveness, when tested together with Album & Track Popularity and Number of Followers. In this case, Danceability is more likely to influence artist popularity than other musical attributes.")
    col22.markdown("However, if I select Danceability as one of my final predictors, it is inconsistent with the predictor of Level of Energy, which was being previously selected as one of the final category predictors. It seems that despite more popular artists tend to have more energetic and danceable tracks (shown in the facet plots), the music attributes like danceability and energy still doesn't contribute much to the artist's popularity and success. Therefore, the musical attribute variables will not be used as the final predictors for the model.")
    
    col23.markdown("Results with Danceability")
    show_prediction_preview(col23, ['album_popularity', 'followers', 'track_popularity', 'danceability'])
    col24.markdown("Results with Liveness")
    show_prediction_preview(col24, ['album_popularity', 'followers', 'track_popularity', 'liveness'])
    
    
    st.header("Final Predictors")
    
    st.markdown("Through the experimentation and testing, the final predictors that I will use are: Genres, Main Label, Album Popularity, Followers, and Track Popularity.")
    st.markdown("Using these variables as predictors for the model generates a result with an accuracy of 92.3%, far surpassed the benchmark rate of accuracy (74.57%)! The model's outcome is overall successful, as it uses the most effective predictors to determine the artist's popularity based on the information within a huge dataset.")
    
    show_prediction_preview(st, ['genres', 'main_label', 'album_popularity', 'followers', 'track_popularity'])




if selected=="Conclusion":
    st.title('Conclusion')
    st.markdown("We have seen that Genres, Main Label, Album Popularity, Followers and Track Popularity creates the highest accuracy of predicting artist popularity, according to the Naive Bayes model. Therefore, the popularity factors like number of followers, album & track popularity can all directly influence artist popularity, while the musical genre and the label that the artist is under is also most likely influence the artist's overall popularity.")
    st.markdown("For the categorical predictors of Genres and Main Label, they contribute to the highest accuracy because of their independence to each other. There are more popular artists with the genres of pop, hip hop, rock, and R&B (rhythm and blues) than the unpopular artists. For the labels, both popular and unpopular artists are mostly under Sony, but a greater portion of unpopular artists are in Warner & Universal than popular artists.")
    
    col1,col2=st.columns([4,5])
    genre_counts = spotify.value_counts(['art_pop_level', 'genres']).rename('count')
    color_genre_map = {'hip hop': color_list[0], 'rock': color_list[1], 'pop': color_list[2],
                       'classical music': color_list[3], 'rhythm and blues': color_list[4],
                       'instrumental': color_list[7], 'world music': color_list[6]}
    popular_genres = genre_counts.loc['Popular'].nlargest(5).reset_index()
    fig1 = px.bar(popular_genres, x='genres', y='count', color='genres', labels=all_cols_dict, width=400, color_discrete_map=color_genre_map, title="Popular Artists' Top 5 Genres")
    fig1.update_traces(marker_line_width=1)
    fig1.update_xaxes(title_text="<b>Genres</b>", title_font_size=14)
    fig1.update_yaxes(title_text="<b>Count</b>", title_font_size=14)
    fig1.update_xaxes(categoryorder='total descending')
    fig1.update_layout(title_x=0.5, title_xanchor='center')
    col1.plotly_chart(fig1)
    
    unpopular_genres = genre_counts.loc['Unpopular'].nlargest(5).reset_index()
    fig2 = px.bar(unpopular_genres, x='genres', y='count', color='genres', labels=all_cols_dict, width=400, color_discrete_map=color_genre_map, title="Unpopular Artists' Top 5 Genres")
    fig2.update_traces(marker_line_width=1)
    fig2.update_xaxes(title_text="<b>Genres</b>", title_font_size=14)
    fig2.update_yaxes(title_text="<b>Count</b>", title_font_size=14)
    fig2.update_xaxes(categoryorder='total descending')
    fig2.update_layout(title_x=0.5, title_xanchor='center')
    col2.plotly_chart(fig2)
    
    label_counts = spotify.value_counts(['art_pop_level', 'main_label']).rename('count').reset_index()
    fig = px.bar(label_counts, x='main_label', y='count', color='main_label', labels=all_cols_dict, facet_col='art_pop_level', category_orders=order_dict, width=1000, title="Popular vs. Unpopular Artists' Main Labels")
    fig.update_xaxes(title_text="<b>Main Labels</b>", title_font_size=14)
    fig.update_yaxes(title_text="<b>Count</b>", title_font_size=14)
    fig.update_yaxes(matches=None)
    fig.update_layout(title_x=0.5, title_xanchor='center')
    st.plotly_chart(fig)
    
    
    st.markdown("For the numeric predictors (Album/Track Popularity and Followers), they result in the highest accuracy because of the large difference in means between the popular and unpopular categories. It is obvious that more popular artists tend to gain much more album/track popularity and followers than unpopular artists.")
    
    final_numeric_titles = ['Album Popularity', 'Number of Followers', 'Track Popularity']
    final_numeric_columns = [numeric_columns_by_title[title] for title in final_numeric_titles]
    fig = popularity_box_plots(final_numeric_columns, final_numeric_titles, 1000, 450)
    fig.update_yaxes(matches=None,title='',showticklabels=True)
    fig.update_xaxes(showticklabels=False,title_text='')
    fig.add_annotation(x=-0.05,y=0.4,text="<b>Value of Each Variable</b>", textangle=-90, xref="paper", yref="paper",font_size=14)
    st.plotly_chart(fig)

    
    st.markdown("Therefore, popular artists tend to have high album & track popularity, higher number of followers, often engage in genres of hip hop, rock & pop, and they are mostly under Sony and Universal labels.")



if selected=="Bibliography":
    st.title("Bibliography")
    st.markdown("The dataset is downloaded from https://www.kaggle.com/datasets/tonygordonjr/spotify-dataset-2023?resource=download&select=spotify_tracks_data_2023.csv, date accessed, 2024-8-1")
    st.markdown("[1] About Spotify, https://newsroom.spotify.com/company-info/, date accessed, 2024-8-1")
    st.markdown("[2] [3] Spotify Popularity Index: A Little Secret to Help You Leverage the Algorithm, https://www.loudlab.org/blog/spotify-popularity-leverage-algorithm/, date accessed, 2024-8-1")
    st.markdown("[4] How we generate popular tracks, https://support.spotify.com/us/artists/article/how-we-generate-popular-tracks/, date accessed, 2024-8-1")
    st.markdown("[5] Data analysis with spotify api, Erick Lopez, Dec 27, 2023, https://medium.com/@eelopez088/data-analysis-with-spotify-api-a1507f48e9b0")
    st.markdown("[6] The most popular music genres in 2023 ranked through Spotify stats, Nov 25, 2023, https://blog.push.fm/12277/popular-music-genres-2023-ranked-spotify-stats/")
    st.markdown("[7] The Secret Sauce Behind Spotify Recommendations, Software Surplus, Jul 29, 2022, https://medium.com/@software.surplus/the-secret-sauce-behind-spotify-recommendations-74a2b3c3642e")
    st.markdown("[8] Rising to the Top: What makes an artist popular on Spotify?, Ilias Paraskevopoulos, Dec 25, 2020, https://iliasparask1.medium.com/rising-to-the-top-drivers-of-spotify-artist-popularity-4ad9be9532d5")
    st.markdown("[9] Independent label vs The Major labels. Pros and Cons!, Peter Moore, Aug 24, 2020, https://medium.com/the-entertainment-engine/independent-label-vs-the-major-labels-pros-and-cons-cf2b6f78e373")


