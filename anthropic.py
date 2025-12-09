from anthropic_admin import AnthropicAdmin

client = AnthropicAdmin(
    admin_api_key="my-anthropic-admin-api-key",
)
api_key = client.admin.api_keys.retrieve(
    "api_key_id",
)
print(api_key.id)