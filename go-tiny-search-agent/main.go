package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/invopop/jsonschema"
	"github.com/openai/openai-go/v2"
)

type Agent struct {
	client         *openai.Client
	getUserMessage func() (string, bool)
	tools          []ToolDefinition
}

type ToolDefinition struct {
	Name        string                    `json:"name"`
	Description string                    `json:"description"`
	InputSchema openai.FunctionParameters `json:"input_schema"`
	Function    func(input json.RawMessage) (string, error)
}

type SearchInput struct {
	Query string `json:"query" jsonschema_description:"The query to be used for web search."`
}

var SearchInputSchema = GenerateSchema[SearchInput]()
var SearchToolDefinition = ToolDefinition{
	Name:        "search",
	Description: "Search the web for information.",
	InputSchema: SearchInputSchema,
	Function:    search,
}

func main() {
	client := openai.NewClient()

	scanner := bufio.NewScanner(os.Stdin)
	getUserMessage := func() (string, bool) {
		if !scanner.Scan() {
			return "", false
		}
		return scanner.Text(), true
	}

	tools := []ToolDefinition{SearchToolDefinition}
	agent := NewAgent(&client, getUserMessage, tools)
	err := agent.Run(context.TODO())
	if err != nil {
		fmt.Printf("Error: %s\n", err.Error())
	}
}

func NewAgent(client *openai.Client, getUserMessage func() (string, bool), tools []ToolDefinition) *Agent {
	return &Agent{
		client:         client,
		getUserMessage: getUserMessage,
		tools:          tools,
	}
}

func (a *Agent) Run(ctx context.Context) error {
	conversation := []openai.ChatCompletionMessageParamUnion{}

	fmt.Println("Chat with GPT (use 'ctrl-c' to quit)")

	readUserInput := true
	for {
		if readUserInput {
			fmt.Print("\u001b[94mYou\u001b[0m: ")
			userInput, ok := a.getUserMessage()
			if !ok {
				break
			}
			userMessage := openai.UserMessage(userInput)
			conversation = append(conversation, userMessage)
		}

		completion, err := a.runInference(ctx, conversation)
		if err != nil {
			panic(err)
		}
		message := completion.Choices[0].Message.ToParam()
		toolCalls := completion.Choices[0].Message.ToolCalls
		conversation = append(conversation, message)

		if len(toolCalls) == 0 {
			readUserInput = true
			continue
		} else {
			for _, toolCall := range toolCalls {
				result := a.executeTool(toolCall.Function.Name, json.RawMessage(toolCall.Function.Arguments))
				conversation = append(conversation, openai.ToolMessage(*result.GetText(), toolCall.ID))
			}
			readUserInput = false
			completion, err = a.runInference(ctx, conversation)
			if err != nil {
				panic(err)
			}
			fmt.Printf("\u001b[93mGPT\u001b[0m: %s\n", completion.Choices[0].Message.Content)
			readUserInput = true
		}
	}

	return nil
}

func (a *Agent) runInference(ctx context.Context, conversation []openai.ChatCompletionMessageParamUnion) (*openai.ChatCompletion, error) {
	openaiTools := []openai.ChatCompletionToolUnionParam{}
	for _, tool := range a.tools {
		openaiTools = append(openaiTools, openai.ChatCompletionFunctionTool(
			openai.FunctionDefinitionParam{
				Name:        tool.Name,
				Description: openai.String(tool.Description),
				Parameters:  tool.InputSchema,
			},
		))
	}
	params := openai.ChatCompletionNewParams{
		Messages: conversation,
		Model:    openai.ChatModelGPT4o,
		Tools:    openaiTools,
	}
	completion, err := a.client.Chat.Completions.New(ctx, params)
	return completion, err
}

func (a *Agent) executeTool(name string, input json.RawMessage) openai.ChatCompletionContentPartUnionParam {
	var toolDef ToolDefinition
	var found bool
	for _, tool := range a.tools {
		if tool.Name == name {
			toolDef = tool
			found = true
			break
		}
	}
	if !found {
		return openai.TextContentPart("Tool not found")
	}
	fmt.Printf("\u001b[92mtool\u001b[0m: %s(%s)\n", name, input)
	response, err := toolDef.Function(input)
	if err != nil {
		return openai.TextContentPart(err.Error())
	}
	return openai.TextContentPart(response)
}

func search(input json.RawMessage) (string, error) {
	var searchInput SearchInput
	err := json.Unmarshal(input, &searchInput)
	if err != nil {
		return "", err
	}

	query := map[string]interface{}{
		"query": searchInput.Query,
		"type":  "auto",
		"contents": map[string]interface{}{
			"text": true,
		},
	}
	requestPayload, err := json.Marshal(query)
	if err != nil {
		return "", err
	}

	client := &http.Client{
		Timeout: 30 * time.Second,
	}
	req, err := http.NewRequest("POST", "https://api.exa.ai/search", bytes.NewBuffer(requestPayload))
	if err != nil {
		return "", err
	}
	req.Header.Set("x-api-key", os.Getenv("EXA_API_KEY"))
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	var searchResult map[string]interface{}
	err = json.Unmarshal(body, &searchResult)
	if err != nil {
		return "", fmt.Errorf("failed to parse JSON response: %w", err)
	}

	return searchResult["results"].([]any)[0].(map[string]any)["text"].(string), nil
}

func GenerateSchema[T any]() openai.FunctionParameters {
	reflector := jsonschema.Reflector{
		AllowAdditionalProperties: false,
		DoNotReference:            true,
	}
	var v T

	schema := reflector.Reflect(v)

	return openai.FunctionParameters{
		"type":       "object",
		"properties": schema.Properties,
	}
}
