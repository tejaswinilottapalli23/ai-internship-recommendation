# AI Internship Recommendation Engine - Collaborative Filtering
# Free Online AI & Data Science Internship Task AI-SS-002

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import json
import warnings
warnings.filterwarnings('ignore')

class InternshipRecommender:
    def __init__(self):
        self.students_df = self.load_students()
        self.internships_df = self.load_internships()
        self.ratings_df = self.load_ratings()
        self.user_item_matrix = self.create_user_item_matrix()
    
    def load_students(self):
        # Sample student data
        data = {
            'student_id': ['S001', 'S002', 'S003', 'S004', 'S005'],
            'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
            'skills': [
                ['python', 'machine learning', 'data science'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript'],
                ['python', 'deep learning', 'computer vision'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'experience_level': ['intermediate', 'beginner', 'intermediate', 'advanced', 'beginner']
        }
        return pd.DataFrame(data)
    
    def load_internships(self):
        # Sample internship data
        data = {
            'internship_id': ['I001', 'I002', 'I003', 'I004', 'I005'],
            'title': [
                'AI Intern',
                'Java Developer',
                'Full Stack Developer',
                'Data Scientist',
                'Android Developer'
            ],
            'required_skills': [
                ['python', 'machine learning', 'tensorflow'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript', 'react'],
                ['python', 'data science', 'pandas', 'scikit-learn'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'duration': ['3 months', '6 months', '3 months', '6 months', '3 months']
        }
        return pd.DataFrame(data)
    
    def load_ratings(self):
        # Sample ratings data (student -> internship ratings)
        data = {
            'student_id': ['S001', 'S001', 'S002', 'S002', 'S003', 'S003', 'S004', 'S004', 'S005'],
            'internship_id': ['I001', 'I003', 'I002', 'I004', 'I001', 'I003', 'I001', 'I004', 'I002'],
            'rating': [5, 4, 5, 3, 4, 5, 5, 4, 3]
        }
        return pd.DataFrame(data)
    
    def create_user_item_matrix(self):
        # Create user-item rating matrix
        matrix = self.ratings_df.pivot(
            index='student_id', 
            columns='internship_id', 
            values='rating'
        ).fillna(0)
        return matrix
    
    def collaborative_filtering(self, student_id, top_n=3):
        """Recommend internships using user-based collaborative filtering"""
        if student_id not in self.user_item_matrix.index:
            return "Student not found"
        
        # Get student ratings
        student_ratings = self.user_item_matrix.loc[student_id]
        
        # Calculate similarity with other students
        similarities = cosine_similarity(
            [student_ratings], 
            self.user_item_matrix.values
        )[0]
        
        # Get top similar students
        similar_students = np.argsort(similarities)[::-1][1:6]
        
        # Get internships rated by similar students
        recommendations = {}
        for idx in similar_students:
            similar_student_id = self.user_item_matrix.index[idx]
            similar_ratings = self.user_item_matrix.loc[similar_student_id]
            
            for internship, rating in similar_ratings.items():
                if student_ratings[internship] == 0 and rating > 0:
                    if internship not in recommendations:
                        recommendations[internship] = []
                    recommendations[internship].append(rating)
        
        # Calculate average rating for each internship
        avg_recommendations = {}
        for internship, ratings in recommendations.items():
            avg_recommendations[internship] = np.mean(ratings)
        
        # Sort by average rating and get top N
        sorted_recs = sorted(
            avg_recommendations.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:top_n]
        
        # Get internship details
        result = []
        for internship_id, score in sorted_recs:
            internship = self.internships_df[
                self.internships_df['internship_id'] == internship_id
            ].iloc[0]
            result.append({
                'internship_id': internship_id,
                'title': internship['title'],
                'domain': internship['domain'],
                'predicted_score': round(score, 2)
            })
        
        return result
    
    def content_based_filtering(self, student_id, top_n=3):
        """Recommend internships using content-based filtering"""
        if student_id not in self.students_df['student_id'].values:
            return "Student not found"
        
        # Get student data
        student = self.students_df[
            self.students_df['student_id'] == student_id
        ].iloc[0]
        
        # Create TF-IDF vectors for internship descriptions
        internship_texts = []
        for idx, row in self.internships_df.iterrows():
            text = ' '.join(row['required_skills']) + ' ' + row['domain']
            internship_texts.append(text)
        
        vectorizer = TfidfVectorizer()
        internship_vectors = vectorizer.fit_transform(internship_texts)
        
        # Create student profile vector
        student_skills = ' '.join(student['skills']) + ' ' + student['domain']
        student_vector = vectorizer.transform([student_skills])
        
        # Calculate similarity
        similarities = cosine_similarity(student_vector, internship_vectors)[0]
        
        # Get top N recommendations
        top_indices = np.argsort(similarities)[::-1][:top_n]
        
        result = []
        for idx in top_indices:
            internship = self.internships_df.iloc[idx]
            result.append({
                'internship_id': internship['internship_id'],
                'title': internship['title'],
                'domain': internship['domain'],
                'similarity_score': round(similarities[idx], 3)
            })
        
        return result
    
    def hybrid_recommendation(self, student_id, top_n=3):
        """Combine collaborative and content-based filtering"""
        collab_recs = self.collaborative_filtering(student_id, top_n*2)
        content_recs = self.content_based_filtering(student_id, top_n*2)
        
        # Combine recommendations with weights
        combined = {}
        weight_collab = 0.6
        weight_content = 0.4
        
        # Add collaborative recommendations
        for rec in collab_recs:
            combined[rec['internship_id']] = {
                'title': rec['title'],
                'domain': rec['domain'],
                'score': rec.get('predicted_score', 0) * weight_collab
            }
        
        # Add content-based recommendations
        for rec in content_recs:
            if rec['internship_id'] in combined:
                combined[rec['internship_id']]['score'] += rec['similarity_score'] * weight_content
            else:
                combined[rec['internship_id']] = {
                    'title': rec['title'],
                    'domain': rec['domain'],
                    'score': rec['similarity_score'] * weight_content
                }
        
        # Sort by score and get top N
        sorted_recs = sorted(
            combined.items(), 
            key=lambda x: x[1]['score'], 
            reverse=True
        )[:top_n]
        
        result = []
        for internship_id, data in sorted_recs:
            result.append({
                'internship_id': internship_id,
                'title': data['title'],
                'domain': data['domain'],
                'combined_score': round(data['score'], 3)
            })
        
        return result

# Usage Example
recommender = InternshipRecommender()

# Get recommendations for a student
student_id = 'S001'
print(f"🎯 Recommendations for Student {student_id}:")
print("\n📊 Collaborative Filtering:")
print(recommender.collaborative_filtering(student_id))

print("\n📊 Content-Based Filtering:")
print(recommender.content_based_filtering(student_id))

print("\n📊 Hybrid Recommendation:")
print(recommender.hybrid_recommendation(student_id))