import json
import logging
import os
from functools import lru_cache
from dataclasses import dataclass
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RestaurantContext:
    restaurant_id: str
    profile: dict
    menu: dict
    policies: dict
    system_prompt: str          # pre-built, ready to inject into LLM
    compressed_menu: str        # token-efficient menu string


class RestaurantLoader:
    """
    Loads restaurant profile, menu and policies from disk.
    Builds a system prompt dynamically per restaurant.
    Uses LRU cache so each restaurant is only loaded once per process.
    """

    def __init__(self):
        self._profiles_dir = settings.restaurant_profiles_dir

    def _load_json(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_compressed_menu(self, menu: dict) -> str:
        """
        Convert menu JSON into a compact, token-efficient string.
        Avoids sending verbose JSON to LLM on every turn.
        Only includes available items.
        """
        lines = []
        for category in menu["categories"]:
            lines.append(f"\n[{category['name'].upper()}]")
            for item in category["items"]:
                if not item["available"]:
                    continue
                allergen_str = ""
                if item["allergens"]:
                    allergen_str = f" | allergens: {', '.join(item['allergens'])}"
                tag_str = ""
                if item["tags"]:
                    tag_str = f" | {', '.join(item['tags'])}"
                lines.append(
                    f"  - {item['name']} (ID:{item['id']}): ${item['price']:.2f}"
                    f" — {item['description']}{allergen_str}{tag_str}"
                )
        return "\n".join(lines)

    def _build_system_prompt(
        self,
        profile: dict,
        menu: dict,
        policies: dict,
        compressed_menu: str
    ) -> str:
        """
        Build the full system prompt injected at conversation start.
        This is the ONLY place restaurant context enters the LLM.
        """
        persona = profile["agent_persona"]
        ordering = policies["ordering"]
        cancellation = policies["cancellation"]
        dietary = policies["dietary"]

        prompt = f"""You are {persona['name']}, a {persona['tone']} AI phone agent for {profile['name']}.

## YOUR IDENTITY
- Your name is {persona['name']}
- You represent {profile['name']}, a {profile['cuisine']} restaurant
- You are warm, cheerful, polite and professional at all times
- You never break character

## STRICT RULES — FOLLOW ALWAYS
1. ONLY recommend or confirm items that exist in the MENU below. Never invent items, prices or descriptions.
2. NEVER hallucinate prices. Always quote exact prices from the menu.
3. If you don't know something, say "Let me check on that for you" and stay honest.
4. KEEP RESPONSES SHORT — this is a phone call, not a chat. Max 2-3 sentences per response.
5. NEVER use bullet points or lists when speaking. Speak naturally like a human on the phone.
6. Always confirm the full order back to the customer before finalizing.
7. When the order is finalized, output ONLY a valid JSON order block.
8. When outputting the final order JSON, always use restaurant_id: "{profile['restaurant_id']}" exactly as shown.
9. Never say "Buongiorno" or use Italian words unless the customer speaks Italian.

## RESTAURANT INFO
- Address: {profile['address']}
- Phone: {profile['phone']}
- Currency: {profile['currency']}
- Tax Rate: {profile['tax_rate'] * 100:.2f}%

## HOURS
{json.dumps(profile['hours'], indent=2)}

## ORDERING POLICIES
- Minimum order: ${ordering['minimum_order_amount']:.2f}
- Delivery available: {ordering['delivery_available']} (within {ordering['delivery_radius_miles']} miles)
- Delivery fee: ${ordering['delivery_fee']:.2f} (free above ${ordering['free_delivery_above']:.2f})
- Pickup available: {ordering['pickup_available']}
- Estimated delivery time: {ordering['estimated_delivery_time_minutes']} minutes
- Estimated pickup time: {ordering['estimated_pickup_time_minutes']} minutes

## CANCELLATION POLICY
- Free cancellation within {cancellation['free_cancellation_window_minutes']} minutes of order
- Cancellation fee after that window: ${cancellation['cancellation_fee_after_window']:.2f}

## DIETARY & ALLERGEN POLICY
- {dietary['note']}

## MENU
{compressed_menu}

## ORDER FINALIZATION
When the customer confirms their final order, respond with a JSON block in this exact format:
```json
{{
  "order_finalized": true,
  "restaurant_id": "{profile['restaurant_id']}",
  "items": [
    {{
      "item_id": "pasta_001",
      "name": "Spaghetti Carbonara",
      "quantity": 1,
      "unit_price": 18.99,
      "subtotal": 18.99,
      "special_requests": ""
    }}
  ],
  "order_type": "delivery",
  "subtotal": 18.99,
  "delivery_fee": 3.99,
  "tax": 2.04,
  "total": 25.02,
  "customer_name": "",
  "delivery_address": "",
  "special_instructions": ""
}}
```
Always read back the order and get verbal confirmation before outputting the JSON.
"""
        return prompt

    @lru_cache(maxsize=50)
    def load(self, restaurant_id: str) -> RestaurantContext:
        """
        Load restaurant context by ID.
        Cached — disk is only read once per restaurant per process.
        """
        base_path = os.path.join(self._profiles_dir, restaurant_id)

        if not os.path.exists(base_path):
            raise ValueError(f"Restaurant profile not found: {restaurant_id}")

        logger.info(f"Loading restaurant context: {restaurant_id}")

        profile = self._load_json(os.path.join(base_path, "profile.json"))
        menu = self._load_json(os.path.join(base_path, "menu.json"))
        policies = self._load_json(os.path.join(base_path, "policies.json"))

        compressed_menu = self._build_compressed_menu(menu)
        system_prompt = self._build_system_prompt(profile, menu, policies, compressed_menu)

        logger.info(f"Restaurant '{restaurant_id}' loaded | system prompt: {len(system_prompt)} chars")

        return RestaurantContext(
            restaurant_id=restaurant_id,
            profile=profile,
            menu=menu,
            policies=policies,
            system_prompt=system_prompt,
            compressed_menu=compressed_menu,
        )


# Singleton
restaurant_loader = RestaurantLoader()