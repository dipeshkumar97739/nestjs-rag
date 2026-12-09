import { Module } from '@nestjs/common';
import { ConfigModule } from '@nestjs/config';
import { IngestionModule } from './ingestion/ingestion.module';

@Module({
  imports: [ConfigModule.forRoot({ isGlobal: true }), IngestionModule],
  controllers: [],
})
export class AppModule {}