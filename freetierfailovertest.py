# """
# web_search_test.py
# 
# Simple multi-provider web search with automatic failover.
# 
# Providers:
#     - Tavily
#     - Exa
#     - Brave
# 
# Configuration is intentionally embedded as JSON for testing.
# Edit SEARCH_CONFIG below and run the script.
# 
# Requirements:
#     pip install requests
# """

import json
import sys
import requests


# ============================================================
# CONFIGURATION
# ============================================================
#
# Put your API keys here while testing.
#
# Providers are attempted in the order listed.
#
# Set "enabled": false to temporarily disable a provider.
#
# "max_results" controls how many results we ask each provider for.
#
SEARCH_CONFIG = r"""
{
    "max_results": 5,

    "providers": [
        {
            "name": "tavily",
            "enabled": false,
            "api_key": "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"
        },

        {
            "name": "exa",
            "enabled": true,
            "api_key": "fd7ebf5c-9324-469b-adc6-545c846f738e"
        },

        {
            "name": "brave",
            "enabled": false,
            "api_key": "PUT_BRAVE_KEY_HERE"
        }
    ]
}
"""


# ============================================================
# TEST SEARCH
# ============================================================

SEARCH_QUERY = "What are the latest developments in local AI image models?"


# ============================================================
# HTTP SETTINGS
# ============================================================

REQUEST_TIMEOUT = 30

HEADERS = {
    "User-Agent": "MultiSearchTest/1.0"
}


# ============================================================
# EXCEPTIONS
# ============================================================

class SearchError(Exception):
    """Base class for search errors."""


class QuotaError(SearchError):
    """Provider has exhausted its quota or credits."""


class AuthenticationError(SearchError):
    """API key is invalid or unauthorized."""


class RateLimitError(SearchError):
    """Provider is temporarily rate limited."""


class TemporaryProviderError(SearchError):
    """Provider had a temporary/server/network problem."""


# ============================================================
# COMMON HELPERS
# ============================================================

def validate_api_key(provider_name, api_key):
    """Return False for obviously unconfigured keys."""

    if not api_key:
        return False

    placeholders = [
        "PUT_TAVILY_KEY_HERE",
        "PUT_EXA_KEY_HERE",
        "PUT_BRAVE_KEY_HERE",
        "YOUR_API_KEY",
        "PUT_KEY_HERE"
    ]

    return api_key not in placeholders


def check_http_error(response, provider):
    """
    Convert common HTTP status codes into useful exceptions.
    """

    status = response.status_code

    if status in (401, 403):
        raise AuthenticationError(
            f"{provider}: authentication/permission error (HTTP {status})"
        )

    if status == 429:
        raise RateLimitError(
            f"{provider}: rate limit or quota exceeded (HTTP 429)"
        )

    if status >= 500:
        raise TemporaryProviderError(
            f"{provider}: server error (HTTP {status})"
        )

    if status >= 400:
        raise SearchError(
            f"{provider}: HTTP error {status}: {response.text[:300]}"
        )


# ============================================================
# TAVILY
# ============================================================

def search_tavily(api_key, query, max_results):
    """
    Search using Tavily Search API.
    """

    url = "https://api.tavily.com/search"

    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic"
    }

    try:
        response = requests.post(
            url,
            json=payload,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        raise TemporaryProviderError(f"tavily: network error: {e}")

    check_http_error(response, "tavily")

    try:
        data = response.json()
    except ValueError:
        raise SearchError("tavily: invalid JSON response")

    results = []

    for item in data.get("results", []):
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
            "score": item.get("score"),
            "source": "tavily"
        })

    return results


# ============================================================
# EXA
# ============================================================

def search_exa(api_key, query, max_results):
    """
    Search using Exa Search API.
    """

    url = "https://api.exa.ai/search"

    payload = {
        "query": query,
        "numResults": max_results,
        "contents": {
            "text": {
                "maxCharacters": 1000
            }
        }
    }

    headers = {
        **HEADERS,
        "x-api-key": api_key,
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        raise TemporaryProviderError(f"exa: network error: {e}")

    check_http_error(response, "exa")

    try:
        data = response.json()
    except ValueError:
        raise SearchError("exa: invalid JSON response")

    results = []

    for item in data.get("results", []):
        text = item.get("text", "")

        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": text,
            "score": item.get("score"),
            "source": "exa"
        })

    return results


# ============================================================
# BRAVE
# ============================================================

def search_brave(api_key, query, max_results):
    """
    Search using Brave Search API.
    """

    url = "https://api.search.brave.com/res/v1/web/search"

    headers = {
        **HEADERS,
        "Accept": "application/json",
        "X-Subscription-Token": api_key
    }

    params = {
        "q": query,
        "count": max_results
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        raise TemporaryProviderError(f"brave: network error: {e}")

    check_http_error(response, "brave")

    try:
        data = response.json()
    except ValueError:
        raise SearchError("brave: invalid JSON response")

    results = []

    web_results = data.get("web", {}).get("results", [])

    for item in web_results:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("description", ""),
            "score": None,
            "source": "brave"
        })

    return results


# ============================================================
# PROVIDER DISPATCH
# ============================================================

PROVIDER_FUNCTIONS = {
    "tavily": search_tavily,
    "exa": search_exa,
    "brave": search_brave
}


# ============================================================
# MAIN SEARCH FUNCTION
# ============================================================

def web_search(query, config):
    """
    Try providers in configured order.

    Returns:

        {
            "query": "...",
            "provider": "...",
            "results": [...]
        }

    Raises RuntimeError if all enabled providers fail.
    """

    max_results = config.get("max_results", 5)

    failures = []

    for provider_config in config.get("providers", []):

        name = provider_config.get("name", "").lower().strip()

        if not provider_config.get("enabled", True):
            print(f"[SKIP] {name}: disabled")
            continue

        api_key = provider_config.get("api_key", "")

        if not validate_api_key(name, api_key):
            print(f"[SKIP] {name}: no API key configured")
            continue

        function = PROVIDER_FUNCTIONS.get(name)

        if function is None:
            print(f"[SKIP] {name}: unknown provider")
            continue

        print(f"[TRY ] {name}")

        try:

            results = function(
                api_key,
                query,
                max_results
            )

            if not results:
                print(f"[FAIL] {name}: returned no results")

                failures.append({
                    "provider": name,
                    "error": "No results returned"
                })

                continue

            print(f"[ OK ] {name}: {len(results)} results")

            return {
                "query": query,
                "provider": name,
                "results": results
            }

        except AuthenticationError as e:

            print(f"[AUTH] {e}")

            failures.append({
                "provider": name,
                "error": str(e)
            })

            # An invalid key won't magically become valid by retrying.
            # Continue to the next provider.
            continue

        except (QuotaError, RateLimitError) as e:

            print(f"[QUOTA] {e}")

            failures.append({
                "provider": name,
                "error": str(e)
            })

            # Try the next provider.
            continue

        except TemporaryProviderError as e:

            print(f"[TEMP] {e}")

            failures.append({
                "provider": name,
                "error": str(e)
            })

            # Try the next provider.
            continue

        except SearchError as e:

            print(f"[FAIL] {e}")

            failures.append({
                "provider": name,
                "error": str(e)
            })

            continue

        except Exception as e:

            print(f"[UNEXPECTED] {name}: {e}")

            failures.append({
                "provider": name,
                "error": f"Unexpected error: {e}"
            })

            continue

    raise RuntimeError(
        "All configured search providers failed.\n"
        + json.dumps(failures, indent=2)
    )


# ============================================================
# PROGRAM ENTRY
# ============================================================

def main():

    try:
        config = json.loads(SEARCH_CONFIG)
    except json.JSONDecodeError as e:
        print("ERROR: SEARCH_CONFIG contains invalid JSON")
        print(e)
        sys.exit(1)

    print()
    print("=" * 70)
    print("MULTI-PROVIDER WEB SEARCH TEST")
    print("=" * 70)
    print()
    print("Query:")
    print(SEARCH_QUERY)
    print()

    try:

        result = web_search(
            SEARCH_QUERY,
            config
        )

    except Exception as e:

        print()
        print("=" * 70)
        print("SEARCH FAILED")
        print("=" * 70)
        print()
        print(str(e))
        sys.exit(1)

    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print()

    # Human-readable summary

    for i, item in enumerate(result["results"], start=1):

        print(f"{i}. {item['title']}")
        print(f"   URL: {item['url']}")

        if item["snippet"]:
            print(f"   {item['snippet']}")

        if item.get("score") is not None:
            print(f"   Score: {item['score']}")

        print()

    # Machine/LLM-friendly JSON output

    print("=" * 70)
    print("JSON OUTPUT")
    print("=" * 70)
    print()

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

'''
Run # 1

(.venv) L:/CoraCortex>python freetierfailovertest.py

======================================================================
MULTI-PROVIDER WEB SEARCH TEST
======================================================================

Query:
What are the latest developments in local AI image models?

[TRY ] tavily
[ OK ] tavily: 5 results

======================================================================
RESULTS
======================================================================

1. Best Local AI Image Models for Mac (2026 Guide)
   URL: https://medium.com/@michael.hannecke/the-best-local-ai-image-models-for-mac-in-2026-flux-vs-qwen-vs-sdxl-c68956c0cde0
   Locally this is the most exciting construction site of 2026, and there’s real progress. FLUX.2 [dev] can combine up to ten reference images and keep character, product, and style consistent — all in the same model, no separate setup needed. Alongside it, specialists have established themselves: Qwen-Image-Edit-2511 with markedly improved character consistency and multi-image fusion, FLUX.1 Kontext [dev] for instruction-based editing (“say in words what should change”), and OmniGen2 as a unified [...] Just behind it, several models play in a league that’s more than enough for almost any purpose: the older but very mature FLUX.1 [dev] (12B, with a huge LoRA ecosystem and — handy for the Mac — MLX acceleration), Qwen-Image 2512, whose December revision shows “dramatically less AI look” on human subjects, and SD 3.5 Large. If you’re after maximum prompt adherence for composition, also keep HiDream-I1 (17B, MIT license) on your radar — strong, but memory-hungry. [...] Local is remarkably competitive in 2026: on aesthetics, FLUX.2 is close to Midjourney; on text in image, Qwen-Image is the local leader; and on editing, the open world is closing the gap piece by piece. What you realistically don’t get locally is that last mile of convenience and world knowledge the closed models deliver in one flow — what you do get is full control, privacy, no running costs, and the speed of your own hardware.
   Score: 0.78393924

2. Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen
   URL: https://localaimaster.com/blog/best-local-image-models-compared
   For most people in 2026, the best local AI image generation model is FLUX.1 [dev] (12B) for prompt adherence and photorealism, SDXL 1.0 (3.5B) for the deepest LoRA and style ecosystem, and Qwen-Image (20B MMDiT, open-sourced Aug 2025) when you need readable text inside the image. If you are short on VRAM or want sub-second generations, Alibaba's Z-Image Turbo (6B, released Nov 27 2025) and FLUX.2 [klein] 4B (Jan 2026, Apache 2.0, ~13 GB) are the speed picks. There is no single winner — the [...] Z-Image Turbo (6B) — Alibaba's Tongyi Lab released it on November 27, 2025. It's a step-distilled model that produces a high-quality image in just 8 inference steps — Alibaba reports about 2.3 seconds for a 1024x1024 image on an RTX 4090 — and is designed to fit comfortably in under 16 GB of VRAM on consumer cards. It's Apache 2.0, so commercial use is fine. The tradeoff: as a new model, its LoRA ecosystem is still tiny. [...] Every model here runs fully on your own GPU through ComfyUI, with no cloud, no per-image fees, and no usage logging. The tradeoffs are real though: the newest, most accurate models (FLUX.2 [dev], Qwen-Image) are large, while the lightest models give up some quality or ride on a smaller LoRA library. Let's break it down.

## What are the best local AI image models in 2026?
   Score: 0.72418857

3. Image Generation :: LocalAI
   URL: https://localai.io/docs/features/image-generation
   | `AutoPipelineForText2Image` | Automatic detection pipeline for text to image |
| `VideoDiffusionPipeline` | Video diffusion pipeline |
| `StableDiffusion3Pipeline` | Stable diffusion 3 pipeline |
| `FluxPipeline` | Flux pipeline |
| `FluxTransformer2DModel` | Flux transformer 2D model |
| `SanaPipeline` | Sana pipeline | [...] `StableDiffusionPipeline`
`StableDiffusionImg2ImgPipeline`
`StableDiffusionDepth2ImgPipeline`
`DiffusionPipeline`
`StableDiffusionXLPipeline`
`StableVideoDiffusionPipeline`
`AutoPipelineForText2Image`
`VideoDiffusionPipeline`
`StableDiffusion3Pipeline`
`FluxPipeline`
`FluxTransformer2DModel`
`SanaPipeline`

##### Advanced: Additional parameters

Additional arbitrary parameters can be specified in the option field in key/value separated by `:`:

`:`
`name: animagine-xl
options:
- "cfg_scale:6"` [...] `vae_decode_only` is still accepted for backwards compatibility but is now a no-op: upstream removed the flag and the model decides automatically.

`vae_decode_only`

#### VAE tiling

Sampling runs in a small latent space, but the final VAE decode expands it to full resolution and needs one large compute buffer. At 1024x1024 that buffer can exceed 8 GB, which is enough to fail on a GPU that has plenty of memory overall:
   Score: 0.6369636

4. The Four Best Locally Run Image Models - Odyssey
   URL: https://odysseyapp.io/blog/the-four-best-locally-run-image-models
   ## Flux

The Flux series of models took the AI art community by storm and have quickly become one of the most popular locally run models available. Image quality is consistent, spans a wide range of styles, and is able to handle difficult things like hands and text extremely well. Prompt adherence is also an advantage, which puts the Flux series of models squarely at the top for locally run AI models.

Image generated using Flux [...] ## Stable Diffusion 3 (maybe)

The last model we want to highlight is Stable Diffusion 3 - with one big caveat: the jury is still out. When Stability AI first released Stable Diffusion, they released a smaller model that had some major issues dealing with human anatomy. Bodies looked contorted, limbs were often askew, and the model really struggled with the types of generation that earlier models excelled at. [...] By releasing the model under a The CreativeML OpenRAIL M license, developers could not only download the model but build on top of it. This led to development of pre-processors such as ControlNet which let you completely control the output of an image. Also, because of how long SD1.5 has been around, there are a large number of fine tuned models that use SD1.5 as a base to build a better model, such as:
   Score: 0.60077465

5. AI Updates Today (September 2026) – Latest AI Model Releases
   URL: https://llm-stats.com/llm-updates
   1Kimi K2.8 Preview

2Kimi K3

3Kimi K2.7 Code

4 models in 6 mo

AMJJASShanghai AI Laboratory

### Shanghai AI Laboratory

1 models•Updated 1w ago

Recent Models

1Atria Dawn Preview

1 models in 6 mo

AMJJASOpenAI

### OpenAI

67 models•Updated 1w ago

Recent Models

1GPT-Live-1

2GPT Image 2.5 Flare

3GPT Image 2.5 Sunburst

8 models in 6 mo

AMJJASDeepSeek

### DeepSeek

28 models•Updated 1w ago

Recent Models

1DeepSeek-V4.1-Flash

2DeepSeek-V4-Flash-Vision-Exp

3DeepSeek-V4-Pro-0813
   Score: 0.529191

======================================================================
JSON OUTPUT
======================================================================

{
  "query": "What are the latest developments in local AI image models?",
  "provider": "tavily",
  "results": [
    {
      "title": "Best Local AI Image Models for Mac (2026 Guide)",
      "url": "https://medium.com/@michael.hannecke/the-best-local-ai-image-models-for-mac-in-2026-flux-vs-qwen-vs-sdxl-c68956c0cde0",
      "snippet": "Locally this is the most exciting construction site of 2026, and there’s real progress. FLUX.2 [dev] can combine up to ten reference images and keep character, product, and style consistent — all in the same model, no separate setup needed. Alongside it, specialists have established themselves: Qwen-Image-Edit-2511 with markedly improved character consistency and multi-image fusion, FLUX.1 Kontext [dev] for instruction-based editing (“say in words what should change”), and OmniGen2 as a unified [...] Just behind it, several models play in a league that’s more than enough for almost any purpose: the older but very mature FLUX.1 [dev] (12B, with a huge LoRA ecosystem and — handy for the Mac — MLX acceleration), Qwen-Image 2512, whose December revision shows “dramatically less AI look” on human subjects, and SD 3.5 Large. If you’re after maximum prompt adherence for composition, also keep HiDream-I1 (17B, MIT license) on your radar — strong, but memory-hungry. [...] Local is remarkably competitive in 2026: on aesthetics, FLUX.2 is close to Midjourney; on text in image, Qwen-Image is the local leader; and on editing, the open world is closing the gap piece by piece. What you realistically don’t get locally is that last mile of convenience and world knowledge the closed models deliver in one flow — what you do get is full control, privacy, no running costs, and the speed of your own hardware.",
      "score": 0.78393924,
      "source": "tavily"
    },
    {
      "title": "Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen",
      "url": "https://localaimaster.com/blog/best-local-image-models-compared",
      "snippet": "For most people in 2026, the best local AI image generation model is FLUX.1 [dev] (12B) for prompt adherence and photorealism, SDXL 1.0 (3.5B) for the deepest LoRA and style ecosystem, and Qwen-Image (20B MMDiT, open-sourced Aug 2025) when you need readable text inside the image. If you are short on VRAM or want sub-second generations, Alibaba's Z-Image Turbo (6B, released Nov 27 2025) and FLUX.2 [klein] 4B (Jan 2026, Apache 2.0, ~13 GB) are the speed picks. There is no single winner — the [...] Z-Image Turbo (6B) — Alibaba's Tongyi Lab released it on November 27, 2025. It's a step-distilled model that produces a high-quality image in just 8 inference steps — Alibaba reports about 2.3 seconds for a 1024x1024 image on an RTX 4090 — and is designed to fit comfortably in under 16 GB of VRAM on consumer cards. It's Apache 2.0, so commercial use is fine. The tradeoff: as a new model, its LoRA ecosystem is still tiny. [...] Every model here runs fully on your own GPU through ComfyUI, with no cloud, no per-image fees, and no usage logging. The tradeoffs are real though: the newest, most accurate models (FLUX.2 [dev], Qwen-Image) are large, while the lightest models give up some quality or ride on a smaller LoRA library. Let's break it down.\n\n## What are the best local AI image models in 2026?",
      "score": 0.72418857,
      "source": "tavily"
    },
    {
      "title": "Image Generation :: LocalAI",
      "url": "https://localai.io/docs/features/image-generation",
      "snippet": "| `AutoPipelineForText2Image` | Automatic detection pipeline for text to image |\n| `VideoDiffusionPipeline` | Video diffusion pipeline |\n| `StableDiffusion3Pipeline` | Stable diffusion 3 pipeline |\n| `FluxPipeline` | Flux pipeline |\n| `FluxTransformer2DModel` | Flux transformer 2D model |\n| `SanaPipeline` | Sana pipeline | [...] `StableDiffusionPipeline`\n`StableDiffusionImg2ImgPipeline`\n`StableDiffusionDepth2ImgPipeline`\n`DiffusionPipeline`\n`StableDiffusionXLPipeline`\n`StableVideoDiffusionPipeline`\n`AutoPipelineForText2Image`\n`VideoDiffusionPipeline`\n`StableDiffusion3Pipeline`\n`FluxPipeline`\n`FluxTransformer2DModel`\n`SanaPipeline`\n\n##### Advanced: Additional parameters\n\nAdditional arbitrary parameters can be specified in the option field in key/value separated by `:`:\n\n`:`\n`name: animagine-xl\noptions:\n- \"cfg_scale:6\"` [...] `vae_decode_only` is still accepted for backwards compatibility but is now a no-op: upstream removed the flag and the model decides automatically.\n\n`vae_decode_only`\n\n#### VAE tiling\n\nSampling runs in a small latent space, but the final VAE decode expands it to full resolution and needs one large compute buffer. At 1024x1024 that buffer can exceed 8 GB, which is enough to fail on a GPU that has plenty of memory overall:",
      "score": 0.6369636,
      "source": "tavily"
    },
    {
      "title": "The Four Best Locally Run Image Models - Odyssey",
      "url": "https://odysseyapp.io/blog/the-four-best-locally-run-image-models",
      "snippet": "## Flux\n\nThe Flux series of models took the AI art community by storm and have quickly become one of the most popular locally run models available. Image quality is consistent, spans a wide range of styles, and is able to handle difficult things like hands and text extremely well. Prompt adherence is also an advantage, which puts the Flux series of models squarely at the top for locally run AI models.\n\nImage generated using Flux [...] ## Stable Diffusion 3 (maybe)\n\nThe last model we want to highlight is Stable Diffusion 3 - with one big caveat: the jury is still out. When Stability AI first released Stable Diffusion, they released a smaller model that had some major issues dealing with human anatomy. Bodies looked contorted, limbs were often askew, and the model really struggled with the types of generation that earlier models excelled at. [...] By releasing the model under a The CreativeML OpenRAIL M license, developers could not only download the model but build on top of it. This led to development of pre-processors such as ControlNet which let you completely control the output of an image. Also, because of how long SD1.5 has been around, there are a large number of fine tuned models that use SD1.5 as a base to build a better model, such as:",
      "score": 0.60077465,
      "source": "tavily"
    },
    {
      "title": "AI Updates Today (September 2026) – Latest AI Model Releases",
      "url": "https://llm-stats.com/llm-updates",
      "snippet": "1Kimi K2.8 Preview\n\n2Kimi K3\n\n3Kimi K2.7 Code\n\n4 models in 6 mo\n\nAMJJASShanghai AI Laboratory\n\n### Shanghai AI Laboratory\n\n1 models•Updated 1w ago\n\nRecent Models\n\n1Atria Dawn Preview\n\n1 models in 6 mo\n\nAMJJASOpenAI\n\n### OpenAI\n\n67 models•Updated 1w ago\n\nRecent Models\n\n1GPT-Live-1\n\n2GPT Image 2.5 Flare\n\n3GPT Image 2.5 Sunburst\n\n8 models in 6 mo\n\nAMJJASDeepSeek\n\n### DeepSeek\n\n28 models•Updated 1w ago\n\nRecent Models\n\n1DeepSeek-V4.1-Flash\n\n2DeepSeek-V4-Flash-Vision-Exp\n\n3DeepSeek-V4-Pro-0813",
      "score": 0.529191,
      "source": "tavily"
    }
  ]
}

(.venv) L:/CoraCortex>

'''


'''
Run # 2


(.venv) L:/CoraCortex>python freetierfailovertest.py

======================================================================
MULTI-PROVIDER WEB SEARCH TEST
======================================================================

Query:
What are the latest developments in local AI image models?

[SKIP] tavily: disabled
[TRY ] exa
[ OK ] exa: 5 results

======================================================================
RESULTS
======================================================================

1. TECHSHOTS | <!-- -->Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing
   URL: https://www.techshotsapp.com/technology/black-forest-labs-unveils-flux1-kontext-ai-models-for-advanced-image-generation-and-editing
   TECHSHOTS | Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing

 Sunday, 20 September, 2026

### Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing

By Isha

Black Forest Labs has introduced Flux.1 Kontext, a suite of AI models capable of both generating and editing images using text prompts and reference images. The lineup includes Flux.1 Kontext Pro, offering iterative refinement while preserving image styles, and Flux.1 Kontext Max, optimized for speed and prompt adherence. An open version, Flux.1 Kontext Dev, is available in private beta for research. Users can access these models via a new playground with 200 free credits.

##### Contact

- Messy Desk Media Pvt Ltd, 44, Backary Portion, 2nd Floor, Regal Building, Connaught Place, New Delhi, 110001
- akhilesh@techshotsapp.com
- +91 95602 56622 (+919560256622)

2. What Is Qwen-Image-2.1? Native 2K Editing
   URL: https://kie.ai/blog/what-is-qwen-image-2-1
   What Is Qwen-Image-2.1? Native 2K Editing

# What Is Qwen-Image-2.1? Native 2K Editing

Kenji Tanaka

Inference Systems Writer

 Published: September 20, 2026

TLDR Qwen-Image-2.1 combines native 2K generation, image editing, typography, and alpha support. Public weights and pricing are not confirmed.

# Inside Qwen-Image-2.1: Native 2K Generation and Editing

Qwen-Image-2.1 is Alibaba’s Qwen image-generation and editing model that combines native 2K output, professional typography, alpha-channel support, and single-image conditioning; as of September 20, 2026, it is in early access and its public weights and license are not yet confirmed. Qwen Developers announced an open-source release, while ModelScope opened 50 early-access places for experienced creators and developers. The latest evidence therefore describes a pre-release model, not a generally downloadable checkpoint.

## Key Takeaways

- Qwen-Image-2.1 is a multimodal image model for text-to-image generation and image-to-image

3. Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen
   URL: https://localaimaster.com/blog/best-local-image-models-compared
   Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen

## On this page

1. Best local image models in 2026
2. How they were ranked
3. Best for photorealism
4. Best for text in images
5. Best for anime, styles and LoRAs
6. Fastest / lowest-VRAM
7. Speed on real hardware
8. Honest verdict
9. Key Takeaways
10. Next Steps

# Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen

June 20, 2026 12 min read Local AI Master Research Team

📚 AI Learning Path

For most people in 2026, the best local AI image generation model is FLUX.1 [dev] (12B) for prompt adherence and photorealism, SDXL 1.0 (3.5B) for the deepest LoRA and style ecosystem, and Qwen-Image (20B MMDiT, open-sourced Aug 2025) when you need readable text inside the image. If you are short on VRAM or want sub-second generations, Alibaba's Z-Image Turbo (6B, released Nov 27 2025) and FLUX.2 [klein] 4B (Jan 2026, Apache 2.0, ~13 GB) are the speed picks. There is no single winner — the right model depends on whether you care most abou

4. AI Image Models in 2026: How to Choose
   URL: https://www.gradually.ai/en/ai-image-models/
   AI Image Models in 2026: How to Choose

# AI Image Models in 2026: How to Choose

Choose an AI image model by task, access, licensing, and reproducibility. Compare OpenAI, Google, FLUX, Midjourney, Firefly, and more.

Finn Hillebrandt

September 9, 2026

### Table of Contents

Float table of contents

The right AI image model depends on the work around the image. A campaign may need a reliable product reference. A design system may need editable typography. An API workflow may need a fixed model version. A local pipeline may need weights that its license actually permits it to run.

That is why a row of stars for “image quality” is not useful. A score hides the prompt, model version, reference material, evaluation method, and the constraint that decides whether an output can ship. This guide compares current model families by documented capabilities, access path, and terms that deserve checking before a real project starts.

TL;DR Key Takeaways

- Choose a model against a representativ

5. Post-training image models for fandom
   URL: https://blog.character.ai/cai-image-models/
   Post-training image models for fandom

 Sep 16, 2026 5 min read

# Post-training image models for fandom

The best open-source image models make great pictures. Character.ai needed more: the same Character, recognizable through every style, scene, and page a story asks for.

So we made our own. The CAI-Image family is our line of image models, post-trained versions of the open-source Qwen-Image, tuned for Character-driven storytelling.

CAI-Image draws the recently launched (c.ai) Comics and powers image generation across the app, on surfaces like Imagine and Imagine Message.

Character.ai is an entertainment platform built on fandom: Characters that people create, chat with, carry into comics, and soon into video. Through all of it, the Character has to stay recognizable, at a speed and cost that scales to millions of users.

No general-purpose model delivers that combination, so we post-train open models around how people create here, the same approach we take across our stack, inc

======================================================================
JSON OUTPUT
======================================================================

{
  "query": "What are the latest developments in local AI image models?",
  "provider": "exa",
  "results": [
    {
      "title": "TECHSHOTS | <!-- -->Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing",
      "url": "https://www.techshotsapp.com/technology/black-forest-labs-unveils-flux1-kontext-ai-models-for-advanced-image-generation-and-editing",
      "snippet": "TECHSHOTS | Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing\n\n Sunday, 20 September, 2026\n\n### Black Forest Labs Unveils Flux.1 Kontext AI Models for Advanced Image Generation and Editing\n\nBy Isha\n\nBlack Forest Labs has introduced Flux.1 Kontext, a suite of AI models capable of both generating and editing images using text prompts and reference images. The lineup includes Flux.1 Kontext Pro, offering iterative refinement while preserving image styles, and Flux.1 Kontext Max, optimized for speed and prompt adherence. An open version, Flux.1 Kontext Dev, is available in private beta for research. Users can access these models via a new playground with 200 free credits.\n\n##### Contact\n\n- Messy Desk Media Pvt Ltd, 44, Backary Portion, 2nd Floor, Regal Building, Connaught Place, New Delhi, 110001\n- akhilesh@techshotsapp.com\n- +91 95602 56622 (+919560256622)",
      "score": null,
      "source": "exa"
    },
    {
      "title": "What Is Qwen-Image-2.1? Native 2K Editing",
      "url": "https://kie.ai/blog/what-is-qwen-image-2-1",
      "snippet": "What Is Qwen-Image-2.1? Native 2K Editing\n\n# What Is Qwen-Image-2.1? Native 2K Editing\n\nKenji Tanaka\n\nInference Systems Writer\n\n Published: September 20, 2026\n\nTLDR Qwen-Image-2.1 combines native 2K generation, image editing, typography, and alpha support. Public weights and pricing are not confirmed.\n\n# Inside Qwen-Image-2.1: Native 2K Generation and Editing\n\nQwen-Image-2.1 is Alibaba’s Qwen image-generation and editing model that combines native 2K output, professional typography, alpha-channel support, and single-image conditioning; as of September 20, 2026, it is in early access and its public weights and license are not yet confirmed. Qwen Developers announced an open-source release, while ModelScope opened 50 early-access places for experienced creators and developers. The latest evidence therefore describes a pre-release model, not a generally downloadable checkpoint.\n\n## Key Takeaways\n\n- Qwen-Image-2.1 is a multimodal image model for text-to-image generation and image-to-image ",
      "score": null,
      "source": "exa"
    },
    {
      "title": "Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen",
      "url": "https://localaimaster.com/blog/best-local-image-models-compared",
      "snippet": "Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen\n\n## On this page\n\n1. Best local image models in 2026\n2. How they were ranked\n3. Best for photorealism\n4. Best for text in images\n5. Best for anime, styles and LoRAs\n6. Fastest / lowest-VRAM\n7. Speed on real hardware\n8. Honest verdict\n9. Key Takeaways\n10. Next Steps\n\n# Best Local AI Image Models 2026: FLUX vs SDXL vs Qwen\n\nJune 20, 2026 12 min read Local AI Master Research Team\n\n📚 AI Learning Path\n\nFor most people in 2026, the best local AI image generation model is FLUX.1 [dev] (12B) for prompt adherence and photorealism, SDXL 1.0 (3.5B) for the deepest LoRA and style ecosystem, and Qwen-Image (20B MMDiT, open-sourced Aug 2025) when you need readable text inside the image. If you are short on VRAM or want sub-second generations, Alibaba's Z-Image Turbo (6B, released Nov 27 2025) and FLUX.2 [klein] 4B (Jan 2026, Apache 2.0, ~13 GB) are the speed picks. There is no single winner — the right model depends on whether you care most abou",
      "score": null,
      "source": "exa"
    },
    {
      "title": "AI Image Models in 2026: How to Choose",
      "url": "https://www.gradually.ai/en/ai-image-models/",
      "snippet": "AI Image Models in 2026: How to Choose\n\n# AI Image Models in 2026: How to Choose\n\nChoose an AI image model by task, access, licensing, and reproducibility. Compare OpenAI, Google, FLUX, Midjourney, Firefly, and more.\n\nFinn Hillebrandt\n\nSeptember 9, 2026\n\n### Table of Contents\n\nFloat table of contents\n\nThe right AI image model depends on the work around the image. A campaign may need a reliable product reference. A design system may need editable typography. An API workflow may need a fixed model version. A local pipeline may need weights that its license actually permits it to run.\n\nThat is why a row of stars for “image quality” is not useful. A score hides the prompt, model version, reference material, evaluation method, and the constraint that decides whether an output can ship. This guide compares current model families by documented capabilities, access path, and terms that deserve checking before a real project starts.\n\nTL;DR Key Takeaways\n\n- Choose a model against a representativ",
      "score": null,
      "source": "exa"
    },
    {
      "title": "Post-training image models for fandom",
      "url": "https://blog.character.ai/cai-image-models/",
      "snippet": "Post-training image models for fandom\n\n Sep 16, 2026 5 min read \n\n# Post-training image models for fandom\n\nThe best open-source image models make great pictures. Character.ai needed more: the same Character, recognizable through every style, scene, and page a story asks for.\n\nSo we made our own. The CAI-Image family is our line of image models, post-trained versions of the open-source Qwen-Image, tuned for Character-driven storytelling. \n\nCAI-Image draws the recently launched (c.ai) Comics and powers image generation across the app, on surfaces like Imagine and Imagine Message.\n\nCharacter.ai is an entertainment platform built on fandom: Characters that people create, chat with, carry into comics, and soon into video. Through all of it, the Character has to stay recognizable, at a speed and cost that scales to millions of users.\n\nNo general-purpose model delivers that combination, so we post-train open models around how people create here, the same approach we take across our stack, inc",
      "score": null,
      "source": "exa"
    }
  ]
}

(.venv) L:/CoraCortex>

'''