import { Module } from '@nestjs/common';
import { IngestionController } from './ingestion.controller';
import { IngestionService } from './ingestion_qdrant.service';

@Module({
  providers: [IngestionService],
  controllers: [IngestionController],
})
export class IngestionModule {}