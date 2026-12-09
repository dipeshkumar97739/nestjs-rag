import { Document } from '@langchain/core/documents';
import { AIMessage, BaseMessage, HumanMessage, SystemMessage } from '@langchain/core/messages';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { OllamaEmbeddings } from '@langchain/ollama';
import { QdrantVectorStore } from '@langchain/qdrant';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { Injectable, Logger } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { QdrantClient } from '@qdrant/js-client-rest';
import * as fs from 'fs';
import * as path from 'path';

// Import the inner file directly: the package index has a known bug when bundled.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const pdfParse = require('pdf-parse/lib/pdf-parse.js');

@Injectable()
export class IngestionService {
  private readonly logger = new Logger(IngestionService.name);
  private readonly collectionName = 'company_docs_nomic';

  constructor(private config: ConfigService) {}

  // ---------- Helpers ----------

  private getEmbeddings() {
    return new OllamaEmbeddings({
      model: 'nomic-embed-text:v1.5',
      baseUrl: this.config.get<string>('OLLAMA_URL') ?? 'http://localhost:11434',
    });
  }

  private getLlm() {
    return new ChatGoogleGenerativeAI({
      model: 'gemini-2.5-flash',
      temperature: 0,
      apiKey: this.config.get<string>('GOOGLE_API_KEY'),
    });
  }

  private getClient() {
    return new QdrantClient({
      url: this.config.get<string>('QDRANT_URL') ?? 'http://localhost:6333',
      apiKey: this.config.get<string>('QDRANT_API_KEY'),
    });
  }

  private getStore(vectorSize?: number) {
    return new QdrantVectorStore(this.getEmbeddings(), {
      client: this.getClient(),
      collectionName: this.collectionName,
      // only used when the collection is created for the first time
      collectionConfig: vectorSize
        ? { vectors: { size: vectorSize, distance: 'Cosine' } }
        : undefined,
    });
  }

  // nomic works best with these prefixes (used consistently on both sides)
  private docText(text: string) {
    return `search_document: ${text}`;
  }

  private async embedQuery(text: string) {
    return this.getEmbeddings().embedQuery(`search_query: ${text}`);
  }

  private async collectionHasData() {
    const client = this.getClient();
    const { exists } = await client.collectionExists(this.collectionName);
    if (!exists) return 0;
    const { count } = await client.count(this.collectionName, { exact: true });
    return count;
  }

  // ---------- Step 1: Load documents (.txt and .pdf) ----------

  async loadDocuments(docsPath = 'docs'): Promise<Document[]> {
    this.logger.log(`Loading documents from ${docsPath}...`);

    if (!fs.existsSync(docsPath)) {
      throw new Error(
        `The directory ${docsPath} does not exist. Please create it and add your files.`,
      );
    }

    const files = fs
      .readdirSync(docsPath)
      .filter((f) => /\.(txt|pdf)$/i.test(f));

    if (files.length === 0) {
      throw new Error(`No .txt or .pdf files found in ${docsPath}.`);
    }

    const documents: Document[] = [];

    for (const file of files) {
      const filePath = path.join(docsPath, file);
      let text = '';

      try {
        if (file.toLowerCase().endsWith('.pdf')) {
          const data = await pdfParse(fs.readFileSync(filePath));
          text = data.text ?? '';
        } else {
          text = fs.readFileSync(filePath, 'utf-8');
        }
      } catch (e) {
        this.logger.warn(
          `Could not read ${file}: ${e instanceof Error ? e.message : e}`,
        );
        continue;
      }

      if (text.trim().length === 0) {
        this.logger.warn(
          `Skipping ${file}: no text found (empty file or scanned PDF).`,
        );
        continue;
      }

      documents.push(
        new Document({
          pageContent: text,
          metadata: {
            source: filePath,
            fileName: file,
            type: path.extname(file).slice(1).toLowerCase(),
          },
        }),
      );
    }

    if (documents.length === 0) {
      throw new Error('No readable documents found.');
    }

    documents.slice(0, 2).forEach((doc, i) => {
      this.logger.log(`Document ${i + 1}: ${doc.metadata.fileName}`);
      this.logger.log(`  Length: ${doc.pageContent.length} characters`);
      this.logger.log(`  Preview: ${doc.pageContent.slice(0, 100)}...`);
    });

    this.logger.log(`Loaded ${documents.length} documents.`);
    return documents;
  }

  // ---------- Step 2: Split into chunks ----------

  async splitDocuments(
    documents: Document[],
    chunkSize = 1000,
    chunkOverlap = 200,
  ): Promise<Document[]> {
    this.logger.log('Splitting documents into chunks...');

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize,
      chunkOverlap,
      // separators: ["\n\n", "\n", ". ", " ", ""],
    });

    const chunks = (await splitter.splitDocuments(documents)).filter(
      (c) => c.pageContent.trim().length > 0,
    );

    chunks.slice(0, 3).forEach((chunk, i) => {
      this.logger.log(
        `Chunk ${i + 1}: ${chunk.metadata.fileName}, ${chunk.pageContent.length} chars`,
      );
    });
    this.logger.log(`Total chunks: ${chunks.length}`);

    return chunks;
  }

  // ---------- Step 3: Embed with Ollama and store in Qdrant ----------

  async createVectorStore(chunks: Document[]) {
    this.logger.log('Creating embeddings (Ollama) and storing in Qdrant...');

    const embeddings = this.getEmbeddings();
    const expected = (await embeddings.embedQuery('dimension check')).length;
    this.logger.log(`Embedding dimension: ${expected}`);

    const store = this.getStore(expected);

    const batchSize = 32;
    let stored = 0;

    for (let i = 0; i < chunks.length; i += batchSize) {
      const batch = chunks.slice(i, i + batchSize);

      const vectors = await embeddings.embedDocuments(
        batch.map((c) => this.docText(c.pageContent)),
      );

      if (
        vectors.length !== batch.length ||
        vectors.some((v) => v.length !== expected)
      ) {
        throw new Error(
          `Bad embeddings at chunk ${i}. Is Ollama running and is the model pulled?`,
        );
      }

      // vectors come from the prefixed text; the stored text stays clean
      await store.addVectors(vectors, batch);
      stored += batch.length;
      this.logger.log(`Stored ${stored} / ${chunks.length}`);
    }

    this.logger.log(`Vector store created. Stored ${stored}.`);
    return { stored };
  }

  // ---------- Main ingestion pipeline ----------
  // POST /rag/ingest           -> skips if data already exists
  // POST /rag/ingest?reset=true -> deletes the collection and re-ingests

  async ingest(reset = false) {
    this.logger.log('=== RAG Document Ingestion Pipeline ===');

    if (reset) {
      await this.getClient().deleteCollection(this.collectionName);
      this.logger.log('Old collection deleted.');
    }

    const count = await this.collectionHasData();
    if (count > 0) {
      this.logger.log(`✅ Vector store already exists with ${count} chunks.`);
      return { status: 'already_exists', count };
    }

    const documents = await this.loadDocuments(path.join(process.cwd(), 'docs'));
    const chunks = await this.splitDocuments(documents);
    const result = await this.createVectorStore(chunks);

    this.logger.log('✅ Ingestion complete!');
    return {
      status: 'ingested',
      documents: documents.length,
      chunks: chunks.length,
      ...result,
    };
  }

  // ---------- Search only (retrieval) ----------
  // Qdrant with Cosine returns a SIMILARITY score: higher = more similar.

  async search(query: string, k = 3, minScore = 0.5) {
    if ((await this.collectionHasData()) === 0) {
      throw new Error('Collection is empty. Call POST /rag/ingest first.');
    }

    const store = this.getStore();
    const vector = await this.embedQuery(query);
    const results = await store.similaritySearchVectorWithScore(vector, k);

    return results
      .filter(([, score]) => score >= minScore)
      .map(([doc, score]) => ({
        content: doc.pageContent,
        source: doc.metadata.fileName,
        score,
      }));
  }

  // ---------- Full RAG: search Qdrant, then Gemini answers ----------

  async ask(question: string, k = 4, minScore = 0.5) {
    const hits = await this.search(question, k, minScore);

    if (hits.length === 0) {
      return {
        answer: "I don't know. Nothing relevant was found in the documents.",
        sources: [],
      };
    }

    const context = hits
      .map((h) => `[Source: ${h.source}]\n${h.content}`)
      .join('\n\n---\n\n');

    const res = await this.getLlm().invoke([
      [
        'system',
        "Answer using only the provided context. If the answer is not in the context, say you don't know.",
      ],
      ['human', `Context:\n${context}\n\nQuestion: ${question}`],
    ]);

    return {
      answer: res.content,
      sources: [...new Set(hits.map((h) => h.source))],
    };
  }

  // ---------- Chat with memory (history-aware RAG) ----------

  // In memory: one history per session. It resets when the server restarts.
  private histories = new Map<string, BaseMessage[]>();
  private readonly maxHistoryMessages = 10; // last 5 question/answer pairs

  private contentToString(content: unknown): string {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
      return content
        .map((p) => (typeof p === 'string' ? p : ((p as { text?: string }).text ?? '')))
        .join('');
    }
    return String(content ?? '');
  }

  // Step 1: make the question standalone using the history
  private async standaloneQuestion(question: string, history: BaseMessage[]) {
    if (history.length === 0) return question;

    const res = await this.getLlm().invoke([
      new SystemMessage(
        'Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question.',
      ),
      ...history,
      new HumanMessage(`New question: ${question}`),
    ]);

    return this.contentToString(res.content).trim() || question;
  }

  async chat(sessionId: string, question: string, k = 4, minScore = 0.5) {
    const history = this.histories.get(sessionId) ?? [];

    // Step 1: rewrite the follow-up into a standalone question
    const searchQuestion = await this.standaloneQuestion(question, history);
    this.logger.log(`Searching for: ${searchQuestion}`);

    // Step 2: find relevant chunks in Qdrant
    const hits = await this.search(searchQuestion, k, minScore);

    let answer: string;

    if (hits.length === 0) {
      answer =
        "I don't have enough information to answer that question based on the provided documents.";
    } else {
      // Step 3: build the final prompt
      const docs = hits
        .map((h) => `- [${h.source}] ${h.content}`)
        .join('\n');

      const combinedInput = `Based on the following documents, please answer this question: ${question}

Documents:
${docs}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."`;

      // Step 4: get the answer, with history
      const res = await this.getLlm().invoke([
        new SystemMessage(
          'You are a helpful assistant that answers questions based on provided documents and conversation history.',
        ),
        ...history,
        new HumanMessage(combinedInput),
      ]);

      answer = this.contentToString(res.content);
    }

    // Step 5: remember this turn (store the plain question, not the long prompt)
    history.push(new HumanMessage(question), new AIMessage(answer));
    this.histories.set(sessionId, history.slice(-this.maxHistoryMessages));

    return {
      answer,
      searchedFor: searchQuestion,
      sources: [...new Set(hits.map((h) => h.source))],
    };
  }

  clearHistory(sessionId: string) {
    this.histories.delete(sessionId);
    return { status: 'cleared', sessionId };
  }
}